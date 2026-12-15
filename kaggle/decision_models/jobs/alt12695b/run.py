import subprocess as sp, os, json, hashlib, shutil
from pathlib import Path
os.chdir('/tmp')
cuda=Path('/tmp/tdcuda')
cuda.mkdir()
base='https://developer.download.nvidia.com/compute/cuda/redist/'
def download(url,output):
    sp.run(['curl','-fsSL','--retry','4','-o',output,url],check=True)
download(base+'redistrib_13.0.2.json','cuda.json')
packages=json.loads(Path('cuda.json').read_text())
for name in 'cuda_cccl cuda_crt cuda_cudart cuda_culibos cuda_nvcc cuda_nvml_dev libnvptxcompiler libnvvm libcublas'.split():
    package=packages[name]['linux-x86_64']
    print(name,package['sha256'],flush=True)
    download(base+package['relative_path'],'package.tar.xz')
    with open('package.tar.xz','rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==package['sha256']
    sp.run(['tar','xf','package.tar.xz','--strip-components=1','-C',str(cuda)],check=True)
if not (cuda/'lib64').exists(): (cuda/'lib64').symlink_to('lib')
os.environ['PATH']=str(cuda/'bin')+':'+os.environ['PATH']
os.environ['LD_LIBRARY_PATH']=str(cuda/'lib64')+':'+os.environ.get('LD_LIBRARY_PATH','')
os.environ['CUDACXX']=str(cuda/'bin/nvcc')
sp.run(['nvcc','--version'],check=True)

import subprocess as sp,os,shutil,hashlib,json
from pathlib import Path
def run(*args):sp.run(args,check=True)

sha='4c92c5bfb7cab395af9fc0fe0939e34ae5083345'
os.chdir('/tmp')
run('curl','-fsSL','--retry','4','-o','src.tar.gz','https://codeload.github.com/ggml-org/llama.cpp/tar.gz/'+sha)
run('tar','xf','src.tar.gz')
os.chdir('llama.cpp-'+sha)
run('cmake','-B','build','-DGGML_CUDA=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DGGML_CUDA_NO_VMM=ON','-DLLAMA_USE_PREBUILT_UI=OFF','-DLLAMA_BUILD_UI=OFF','-DLLAMA_BUILD_COMMIT='+sha[:9],'-DLLAMA_BUILD_NUMBER=12695','-DCMAKE_BUILD_TYPE=Release','-DGGML_NATIVE=OFF')
run('cmake','--build','build','--target','llama-server','-j',str(min(4,os.cpu_count())))
run('build/bin/llama-server','--version')
run('tar','czf','/kaggle/working/server.tgz','-C','build','bin')
