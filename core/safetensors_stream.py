"""Bounded safetensors spool with exclusive, durable artifact+recipe publication.

Only header descriptors live in memory. Tensor chunks are immediately spooled.
Final and recipe are staged in the destination filesystem; publication is no-clobber.
"""
import json
import math
import os
import shutil
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from safetensors import safe_open
from core.output_naming import recipe_path

DTYPES = {torch.float32:'F32',torch.float64:'F64',torch.float16:'F16',torch.bfloat16:'BF16',torch.uint8:'U8',torch.int8:'I8',torch.int16:'I16',torch.int32:'I32',torch.int64:'I64',torch.bool:'BOOL'}
SIZES = {'F64':8,'F32':4,'F16':2,'BF16':2,'I64':8,'I32':4,'I16':2,'U8':1,'I8':1,'BOOL':1,'F8_E4M3':1,'F8_E5M2':1,'U16':2,'U32':4,'U64':8}


def read_header(path):
    size = os.path.getsize(path)
    with open(path,'rb') as f:
        prefix = f.read(8)
        if len(prefix)!=8: raise ValueError('Truncated safetensors header')
        length = struct.unpack('<Q',prefix)[0]
        if length < 2 or length > min(size-8,100_000_000): raise ValueError('Invalid safetensors header size')
        def unique(pairs):
            result = {}
            for k,v in pairs:
                if k in result: raise ValueError(f'Duplicate header key: {k}')
                result[k]=v
            return result
        header = json.loads(f.read(length),object_pairs_hook=unique)
    cursor=0
    for k,v in sorted(((k,v) for k,v in header.items() if k!='__metadata__'),key=lambda kv:kv[1]['data_offsets']):
        shape=v['shape']; start,end=v['data_offsets']
        if v['dtype'] not in SIZES or any(not isinstance(n,int) or n<0 for n in shape) or start!=cursor or end-start!=math.prod(shape)*SIZES[v['dtype']]:
            raise ValueError(f'Invalid tensor offsets/shape/dtype: {k}')
        cursor=end
    if cursor+8+length!=size: raise ValueError('Invalid safetensors file length')
    return header,8+length


_BLOCK = 4096  # file-system block: direct reads and shared ranges start on one
_READ_DTYPES = {**{name: dtype for dtype, name in DTYPES.items()}, 'F8_E4M3': torch.float8_e4m3fn}


class TensorReader:
    """Reads large tensors past the page cache and fetches the next planned one ahead.

    Two 40 GB checkpoints read side by side took 42 s instead of 72 s memory-mapped
    (median of 5); no gain when the files store their layers in a different order.
    Same get_tensor()/keys() as safe_open, which still serves small tensors and systems
    without direct reads.
    """
    CHUNK = 16 * 1024 * 1024  # a multiple of _BLOCK
    DIRECT_MIN = 1024 * 1024

    def __init__(self, path):
        self._mapped = safe_open(path, framework='pt', device='cpu')  # validates; also the fallback
        header, self._start = read_header(path)
        header.pop('__metadata__', None)
        self._info = header
        self._file = None
        try:
            self._file = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except (AttributeError, OSError):  # Windows, or a file system without direct reads
            pass
        self._readers = ThreadPoolExecutor(4)
        self._ahead = ThreadPoolExecutor(1)
        self._next = {}
        self._pending = {}

    def __enter__(self): return self

    def __exit__(self, *exc):
        self._ahead.shutdown(cancel_futures=True)
        self._readers.shutdown(cancel_futures=True)
        self._pending.clear()
        if self._file is not None: os.close(self._file)
        self._file = None

    def keys(self):
        """In file order, so reading is sequential."""
        return sorted(self._info, key=lambda key: self._info[key]['data_offsets'])

    def plan(self, keys):
        """Announce the reading order."""
        keys = list(keys)
        self._next = dict(zip(keys, keys[1:]))

    def get_tensor(self, key):
        pending = self._pending.pop(key, None)
        tensor = pending.result() if pending else self._read(key)
        following = self._next.get(key)
        if following and following not in self._pending:
            self._pending = {following: self._ahead.submit(self._read, following)}  # drops a skipped one
        return tensor

    def get_slice(self, key):
        return self._mapped.get_slice(key)

    def _read(self, key):
        info = self._info[key]
        dtype = _READ_DTYPES.get(info['dtype'])
        lo, hi = info['data_offsets']
        if self._file is None or dtype is None or hi - lo < self.DIRECT_MIN:
            return self._mapped.get_tensor(key)
        # Direct reads need file offset, length and memory on block borders.
        first = self._start + lo
        skip = first % _BLOCK
        length = -(-(skip + hi - lo) // _BLOCK) * _BLOCK
        buffer = torch.empty(length + _BLOCK, dtype=torch.uint8)
        align = -buffer.data_ptr() % _BLOCK
        view = memoryview(buffer.numpy())[align:align + length]
        wanted = skip + hi - lo

        def fill(start):
            end = min(length, start + self.CHUNK)
            while start < end:
                count = os.preadv(self._file, [view[start:end]], first - skip + start)
                start += count
                if start >= wanted: return  # the last block may end with the file
                if count <= 0 or count % _BLOCK: raise ValueError(f'Truncated source tensor {key}')

        try:
            list(self._readers.map(fill, range(0, length, self.CHUNK)))
        except OSError:  # refused for this file: let the page cache do it
            return self._mapped.get_tensor(key)
        raw = buffer[align + skip:align + wanted]
        if raw.storage_offset() % SIZES[info['dtype']]: raw = raw.clone()
        return raw.view(dtype).reshape(info['shape'])


def padded_header(raw):
    """Pad the JSON header with spaces so the tensor data starts on a file-system block."""
    return raw + b' ' * (-(8 + len(raw)) % _BLOCK)


def append_payload(source, out):
    """Append a whole file. Btrfs/XFS share its blocks, so nothing is written twice."""
    source.flush(); out.flush()
    start = out.tell()
    try:
        import fcntl
        # FICLONERANGE: source fd, source offset, length (0 = to the end), target offset
        fcntl.ioctl(out.fileno(), 0x4020940D, struct.pack('qQQQ', source.fileno(), 0, 0, start))
    except (ImportError, OSError):  # Windows, other file systems, different drives
        out.truncate(start); out.seek(start); source.seek(0)
        shutil.copyfileobj(source, out, 8 * 1024 * 1024)
    else:
        out.seek(0, os.SEEK_END)


def destination(payload, default_name, inputs=()):
    output = payload.get('output_path') or os.path.join(payload.get('output_dir') or os.path.dirname(inputs[0]),payload.get('output_name') or default_name)
    output=os.path.realpath(os.path.expanduser(output))
    if not output.lower().endswith('.safetensors'): output+='.safetensors'
    for path in inputs:
        if output==os.path.realpath(path) or (os.path.exists(output) and os.path.samefile(output,path)):
            raise ValueError('Output must not alias an input')
    if os.path.lexists(output) or os.path.lexists(recipe_path(output)):
        raise FileExistsError(f'Refusing to overwrite existing output/recipe: {output}')
    return output


class TensorSpool:
    def __init__(self, output):
        self.output=output
        os.makedirs(os.path.dirname(output),exist_ok=True)
        # The job runner owns this exact private root and removes it after a killed
        # child exits. Never sweep other staging directories in the output folder.
        stage_root = os.environ.get('DASIWA_H3_STAGE_DIR') or os.path.dirname(output)
        self.temp=tempfile.TemporaryDirectory(prefix='.h3_stage_',dir=stage_root)
        self.data=open(os.path.join(self.temp.name,'payload'),'w+b')
        self.header={}

    def __enter__(self): return self

    def __exit__(self,*exc):
        self.data.close()
        self.temp.cleanup()

    def tensor(self,key,tensor):
        tensor=tensor.detach().cpu().contiguous()
        self.chunks(key,DTYPES[tensor.dtype],list(tensor.shape),(tensor,))

    def chunks(self,key,dtype,shape,chunks):
        if key in self.header: raise ValueError(f'Duplicate output tensor: {key}')
        start=self.data.tell()
        for tensor in chunks:
            tensor=tensor.detach().cpu().contiguous()
            if DTYPES.get(tensor.dtype)!=dtype: raise ValueError('Output chunk dtype mismatch')
            if tensor.is_floating_point() and not torch.isfinite(tensor).all(): raise ValueError(f'Nonfinite/overflow output: {key}')
            self.data.write(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        end=self.data.tell()
        if end-start!=math.prod(shape)*SIZES[dtype]: raise ValueError(f'Output tensor size mismatch: {key}')
        self.header[key]={'dtype':dtype,'shape':list(shape),'data_offsets':[start,end]}

    def copy(self,key,path,info,data_start):
        if key in self.header: raise ValueError(f'Duplicate output tensor: {key}')
        start=self.data.tell()
        lo,hi=info['data_offsets']
        with open(path,'rb') as source:
            source.seek(data_start+lo)
            remaining=hi-lo
            while remaining:
                data=source.read(min(remaining,8*1024*1024))
                if not data: raise ValueError(f'Truncated source tensor {key}')
                self.data.write(data); remaining-=len(data)
        self.header[key]={'dtype':info['dtype'],'shape':info['shape'],'data_offsets':[start,self.data.tell()]}

    def publish(self,metadata,recipe):
        header=dict(self.header)
        header['__metadata__']={str(k):str(v) for k,v in metadata.items()}
        raw=json.dumps(header,separators=(',',':'),allow_nan=False).encode()
        raw=padded_header(raw)
        staged=os.path.join(self.temp.name,'artifact.safetensors')
        with open(staged,'wb') as out:
            out.write(struct.pack('<Q',len(raw))); out.write(raw)
            append_payload(self.data,out)
            out.flush(); os.fsync(out.fileno())
        audited,_=read_header(staged)
        if audited!=header: raise ValueError('Output header audit failed')
        with safe_open(staged,framework='pt',device='cpu') as h:
            if set(h.keys())!=set(self.header): raise ValueError('Output key audit failed')
        side=os.path.join(self.temp.name,'recipe.txt')
        with open(side,'w',encoding='utf-8') as out:
            out.write(recipe); out.flush(); os.fsync(out.fileno())
        # Hard-link publication is atomic and exclusive (rename would overwrite races).
        published_side=False; published_artifact=False
        try:
            os.link(side,recipe_path(self.output)); published_side=True
            os.link(staged,self.output); published_artifact=True
            fd=os.open(os.path.dirname(self.output),os.O_RDONLY|os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
        except BaseException:
            if published_artifact: os.unlink(self.output)
            if published_side: os.unlink(recipe_path(self.output))
            raise
        return recipe_path(self.output)
