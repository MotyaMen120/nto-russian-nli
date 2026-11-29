"""Offline blockwise four-bit storage for pretrained tensors, restored before training.

This is lossy storage: training must start from the restored model, not the original.
pack:    python pack_pretrained.py pack --source MODEL_DIR --output packed_model
restore: python pack_pretrained.py restore --source packed_model --output restored_model
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

CODEBOOK = np.array([-1.,-.6961928,-.52507305,-.3949175,-.28444138,-.18477343,
                     -.0910500,0.,.0795803,.1609302,.2461123,.3379152,
                     .44070983,.562617,.7229568,1.],dtype=np.float32)
MIDPOINTS = (CODEBOOK[:-1]+CODEBOOK[1:])/2
BLOCK = 64


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as stream:
        for data in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(data)
    return h.hexdigest()


def quantize(tensor):
    flat = tensor.reshape(-1)
    size = int(np.ceil(flat.size/BLOCK))*BLOCK
    codes = np.empty(size//2,dtype=np.uint8)
    scales = np.empty(size//BLOCK,dtype=np.float16)
    for start in range(0,size,4*1024*1024):
        end = min(start+4*1024*1024,size)
        values = np.zeros(end-start,dtype=np.float32)
        values[:min(end,flat.size)-start] = flat[start:min(end,flat.size)]
        values = values.reshape(-1,BLOCK)
        s = np.max(np.abs(values),axis=1)
        scales[start//BLOCK:end//BLOCK] = s
        rounded_s = scales[start//BLOCK:end//BLOCK].astype(np.float32)
        values /= np.maximum(rounded_s[:,None],np.finfo(np.float16).tiny)
        indices = np.searchsorted(MIDPOINTS,values).astype(np.uint8).ravel()
        codes[start//2:end//2] = indices[::2] | (indices[1::2]<<4)
    return codes,scales


def dequantize(codes,scales,shape,dtype):
    size = int(np.prod(shape))
    flat = np.empty(size,dtype=np.dtype(dtype))
    for start in range(0,len(codes),2*1024*1024):
        end = min(start+2*1024*1024,len(codes))
        indices = np.empty(2*(end-start),dtype=np.uint8)
        indices[::2] = codes[start:end]&15
        indices[1::2] = codes[start:end]>>4
        values = CODEBOOK[indices].reshape(-1,BLOCK)
        values *= scales[start*2//BLOCK:end*2//BLOCK].astype(np.float32)[:,None]
        count = min(end*2,size)-start*2
        flat[start*2:start*2+count] = values.ravel()[:count]
    return flat.reshape(shape)


def copy_sidecars(source,output):
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.json','.model','.jinja'] and path.name!='packing.json':
            shutil.copyfile(path,output/path.name)


def pack(source,output):
    output.mkdir(parents=True,exist_ok=True)
    arrays, metadata = {}, {}
    with safe_open(source/'model.safetensors',framework='numpy') as tensors:
        for name in tensors.keys():
            tensor = tensors.get_tensor(name)
            if tensor.ndim>=2 and tensor.size>=4096:
                codes,scales = quantize(tensor)
                arrays[name+'.codes'],arrays[name+'.scales'] = codes,scales
                metadata[name] = {'shape':list(tensor.shape),'dtype':str(tensor.dtype),'packed':True}
            else:
                arrays[name] = tensor.copy()
                metadata[name] = {'packed':False}
            print('pack',name,flush=True)
    arrays['__metadata__'] = np.array(json.dumps(metadata))
    np.savez_compressed(output/'weights.npz',**arrays)
    copy_sidecars(source,output)
    description = {'format':'block64-nonlinear4-v1','source_sha256':sha(source/'model.safetensors'),
                   'packed_sha256':sha(output/'weights.npz'),
                   'packed_bytes':(output/'weights.npz').stat().st_size}
    (output/'packing.json').write_text(json.dumps(description,indent=2),encoding='utf-8')
    print(json.dumps(description),flush=True)


def restore(source,output):
    output.mkdir(parents=True,exist_ok=True)
    description = json.loads((source/'packing.json').read_text(encoding='utf-8'))
    if sha(source/'weights.npz')!=description['packed_sha256']:
        raise ValueError('Packed weights checksum mismatch')
    weights, marker = output/'model.safetensors',output/'restoration.json'
    if weights.exists() and marker.exists():
        saved = json.loads(marker.read_text(encoding='utf-8'))
        if saved['packed_sha256']==description['packed_sha256'] and saved['restored_sha256']==sha(weights):
            return output
    state = {}
    with np.load(source/'weights.npz',allow_pickle=False) as archive:
        metadata = json.loads(str(archive['__metadata__']))
        for name,info in metadata.items():
            state[name] = (dequantize(archive[name+'.codes'],archive[name+'.scales'],info['shape'],info['dtype'])
                           if info['packed'] else archive[name].copy())
    temp = output/'weights.tmp'
    save_file(state,temp,metadata={'format':'pt'})
    temp.replace(weights)
    copy_sidecars(source,output)
    restored = {'packed_sha256':description['packed_sha256'],'restored_sha256':sha(weights)}
    if description.get('expected_restored_sha256',restored['restored_sha256']) != restored['restored_sha256']:
        raise ValueError('Restored weights checksum mismatch')
    marker.write_text(json.dumps(restored,indent=2),encoding='utf-8')
    print(json.dumps(restored),flush=True)
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['pack','restore'])
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    (pack if args.command=='pack' else restore)(args.source,args.output)
