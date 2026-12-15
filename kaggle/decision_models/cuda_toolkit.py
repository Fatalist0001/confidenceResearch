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
