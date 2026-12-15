import subprocess as sp,os,shutil,hashlib,json
from pathlib import Path
def run(*args):sp.run(args,check=True)
run('nvidia-smi','-L')
sha='785322d17f2d51e5185cf996a1f4e46d87640841'
os.chdir('/tmp')
run('curl','-fsSL','--retry','4','-o','src.tar.gz','https://codeload.github.com/ggml-org/llama.cpp/tar.gz/'+sha)
run('tar','xf','src.tar.gz')
os.chdir('llama.cpp-'+sha)
driver=next(line.split()[-1] for line in sp.check_output(['ldconfig','-p'],text=True).splitlines() if 'libcuda.so.1 ' in line and 'x86-64' in line)
print('CUDA driver',driver,flush=True)
run('cmake','-B','build','-DGGML_CUDA=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCUDA_cuda_driver_LIBRARY:FILEPATH='+driver,'-DLLAMA_BUILD_COMMIT='+sha[:9],'-DLLAMA_BUILD_NUMBER=12033','-DCMAKE_BUILD_TYPE=Release','-DGGML_NATIVE=OFF')
run('cmake','--build','build','--target','llama-server','-j',str(min(4,os.cpu_count())))
run('build/bin/llama-server','--version')
run('tar','czf','/kaggle/working/server.tgz','-C','build','bin')
