NVCC      ?= nvcc
ARCH      ?= sm_90
NVCCFLAGS  = -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler -Wall,-Wextra

bin/hello_gpu: hello_gpu.cu
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf bin

.PHONY: clean
