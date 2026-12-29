CXX ?= c++
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
CUDA_HOME ?= /usr/local/cuda
CUDA_HOST_ARCH := $(shell uname -m)
CUDA_HOST_TRIPLE := $(shell $(CXX) -dumpmachine)
CUDA_HOST_INCLUDES := -I"$(CUDA_HOME)/include" -I"$(CUDA_HOME)/include/cccl" \
	-I"$(CUDA_HOME)/targets/$(CUDA_HOST_ARCH)-linux/include"
CUDA_HOST_LIBS := -L"$(CUDA_HOME)/lib64" -L"$(CUDA_HOME)/lib" \
	-L"$(CUDA_HOME)/targets/$(CUDA_HOST_ARCH)-linux/lib" \
	-L"$(CUDA_HOME)/lib/$(CUDA_HOST_TRIPLE)" -L"/usr/lib/$(CUDA_HOST_TRIPLE)"
export CUDA_HOME

.PHONY: cpu cuda example test test-host test-cuda sanitize
cpu:
	cargo build --release --locked --features native-cpu

cuda:
	cargo build --release --locked --features cuda

example: cpu
	$(CXX) -std=c++17 -O2 -Iinclude examples/host.cpp -Ltarget/release -llm_blaze -Wl,-rpath,'$$ORIGIN/release' -o target/host
	target/host

test: example
	cargo test --locked --release --features native-cpu
	$(CXX) -std=c++17 -O3 -fopenmp-simd -I native tests/kernels.cpp native/cpu.cpp native/api.cpp -o target/kernel-test
	target/kernel-test

sanitize:
	mkdir -p target
	$(CXX) -std=c++17 -O2 -fopenmp-simd -fno-omit-frame-pointer -fsanitize=address,undefined -I native tests/kernels.cpp native/cpu.cpp native/api.cpp -o target/kernel-sanitize
	target/kernel-sanitize

test-host: cpu
	"$(PYTHON)" -m pytest -q

test-cuda: cuda
	BLAZE_TEST_CUDA=1 "$(PYTHON)" -m pytest -q

.PHONY: llama test-llama
llama:
	cargo build --release --locked --features native-cpu,llama --bin blaze-llama

test-llama: cpu llama
	cargo test --locked --release --features native-cpu,llama --bin blaze-llama
	"$(PYTHON)" -m pytest -q tests/llama_host.py

.PHONY: test-workers
test-workers: cpu
	PYTHONPATH=python "$(PYTHON)" -m torch.distributed.run --standalone --nproc-per-node=2 tests/distributed_host.py

.PHONY: cuda-host test-gpu-native test-workers-cuda
cuda-host: cuda
	$(CXX) -std=c++17 -O2 -Iinclude $(CUDA_HOST_INCLUDES) tests/cuda_host.cpp -Ltarget/release -llm_blaze $(CUDA_HOST_LIBS) -lcudart -Wl,-rpath,'$$ORIGIN/release' -o target/cuda-host

test-gpu-native: cuda-host
	target/cuda-host
	BLAZE_CUDA_FUSION=0 target/cuda-host

test-workers-cuda: cuda
	PYTHONPATH=python "$(PYTHON)" -m torch.distributed.run --standalone --nproc-per-node=2 tests/distributed_host.py --cuda
