#!/bin/bash
# mutb.sh <tag> <file in src/model/qwen4exp> <python file with OLD / NEW strings>
# Builds test_q4x_hc_ple with one mutated object linked before the worktree's libntransformer_lib.a.
set -eu
tag=$1; f=$2; spec=$3
R=/home/prodrifterdk/.hermes/vendor/rocm-10.2/install
W=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w6-y
S=/home/prodrifterdk/.hermes/profiles/backend-pro-plus/cache/scratch/y6/mut; mkdir -p $S
python3 -I - "$W/src/model/qwen4exp/$f" "$S/$tag.cu" "$spec" <<'EOF'
import sys
s = open(sys.argv[1]).read()
ns = {}
exec(open(sys.argv[3]).read(), ns)
assert s.count(ns['OLD']) == 1, 'OLD must occur once'
open(sys.argv[2], 'w').write(s.replace(ns['OLD'], ns['NEW']))
EOF
grep -c MUTANT $S/$tag.cu
CXX=$R/llvm/bin/clang++
INC="-I$W/src/core/hip_compat -I$W/include -I$W/src -I$W/src/model/qwen4exp"
DEF="-DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1"
$CXX -x hip $DEF $INC -O3 -DNDEBUG -std=gnu++20 --offload-arch=gfx1201 -fPIC -fno-finite-math-only -Wno-unused-value -c $S/$tag.cu -o $S/$tag.o
$CXX --hip-link --rtlib=compiler-rt -unwindlib=libgcc --offload-arch=gfx1201 -O3 $W/build-hip/CMakeFiles/test_q4x_hc_ple.dir/tests/test_q4x_hc_ple.cu.o \
  $S/$tag.o $W/build-hip/libntransformer_lib.a $R/lib/libamdhip64.so $R/lib/libhipblas.so -lstdc++ -lm -o $S/test-$tag
ls -la $S/test-$tag
