CC := gcc
BACKEND ?= sycl
SYCL_MODE ?= aot

.DEFAULT_GOAL := all

ifeq ($(BACKEND),sycl)
ICPX ?= $(or $(shell command -v icpx 2>/dev/null),$(firstword $(wildcard /opt/intel/oneapi/compiler/latest/bin/icpx $(HOME)/intel/oneapi/compiler/latest/bin/icpx)),icpx)
OBJDIR := build/sycl/$(SYCL_MODE)
SYCL_FLAGS := -std=c++17 -O2 -fsycl -fsycl-device-code-split=per_source
ifeq ($(SYCL_MODE),aot)
SYCL_FLAGS += -fsycl-targets=spir64_gen -DGPUCC_XE_MODULES
XE_LIBS := -lze_loader
XE_DIR := $(OBJDIR)/native
XE_DECL := $(XE_DIR)/d0.o
XE_PARSE := $(XE_DIR)/d1.o
SYCL_LINK := -Xs "-device acm-g10"
# Cache AOT images for reuse by the compiler and standalone stage tests.
IMAGE := .image
else ifeq ($(SYCL_MODE),jit)
SYCL_FLAGS += -fsycl-targets=spir64
else
$(error SYCL_MODE must be aot or jit)
endif
GPU_CXX := $(ICPX)
GPU_COMPILE = $(SYCL_FLAGS) -DGPUCC_SYCL -x c++
GPU_LINK := $(SYCL_FLAGS) $(SYCL_LINK)
else ifeq ($(BACKEND),cuda)
NVCC ?= nvcc
GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo sm_75)
OBJDIR := build/cuda/$(GPU_ARCH)
GPU_CXX := $(NVCC)
CUDA_FLAGS := -arch=$(GPU_ARCH) -std=c++17
GPU_LINK := $(CUDA_FLAGS) -O2 --ptxas-options=-O1
GPU_COMPILE = $(GPU_LINK)
$(OBJDIR)/frontend.o: GPU_COMPILE := $(CUDA_FLAGS) -O3 --ptxas-options=-O3
$(OBJDIR)/arch_d.o: GPU_COMPILE := $(CUDA_FLAGS) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O2
$(OBJDIR)/main.o: GPU_COMPILE := $(CUDA_FLAGS) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O1
else
$(error BACKEND must be sycl or cuda)
endif

OBJS := $(addprefix $(OBJDIR)/,frontend$(IMAGE).o main.o)
ifeq ($(BACKEND),cuda)
OBJS += $(addprefix $(OBJDIR)/,arch_abc.o arch_d.o)
else
DEVICE_UNITS := sycl_decl sycl_parse sycl_parse_stack sycl_lower sycl_elf sycl_assembly sycl_abc
OBJS += $(addprefix $(OBJDIR)/,$(addsuffix $(IMAGE).o,$(DEVICE_UNITS)) sycl_backend.o) $(XE_DECL) $(XE_PARSE)
endif

all: build/gpucc build/gpucc-client

build $(OBJDIR):
	mkdir -p $@

build/gpucc-client: src/gpucc_client.c src/daemon_security.h | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/test_daemon_security: tests/test_daemon_security.cpp src/daemon_security.h | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -pthread -Isrc $< -o $@

test-daemon-security: build/test_daemon_security build/gpucc-client
	./build/test_daemon_security ./build/gpucc-client

build/test_daemon_ipc: tests/test_daemon_ipc.cpp src/daemon_ipc.hpp src/daemon_security.h | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -pthread $< -o $@

test-daemon-ipc: build/test_daemon_ipc build/gpucc-client
	./build/test_daemon_ipc

build/test_pending_outputs: tests/test_pending_outputs.cpp src/pending_outputs.hpp src/vfs_thread_pool.hpp | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -pthread -Isrc $< -o $@

test-pending-outputs: build/test_pending_outputs
	./build/test_pending_outputs

build/bench_pending_publish: tests/bench_pending_publish.cpp src/pending_outputs.hpp src/vfs_thread_pool.hpp | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -pthread -Isrc $< -o $@

bench-pending-publish: build/bench_pending_publish
	./build/bench_pending_publish

.PHONY: test-daemon-ipc test-pending-outputs bench-pending-publish

$(OBJDIR)/%.o: src/%.cu Makefile | $(OBJDIR)
	$(GPU_CXX) $(GPU_COMPILE) -MMD -MP -c $< -o $@

$(OBJDIR)/gpucc: $(OBJS)
	$(GPU_CXX) $(GPU_LINK) $^ $(XE_LIBS) -o $@

# Keep /proc/self/exe next to ../include for builtin header lookup.
build/gpucc: $(OBJDIR)/gpucc FORCE
	ln -f $< $@

$(OBJDIR)/test_%.o: tests/test_%.cu Makefile | $(OBJDIR)
	$(GPU_CXX) $(GPU_COMPILE) -Isrc -MMD -MP -c $< -o $@

$(OBJDIR)/test_%: $(OBJDIR)/test_%.o
	$(GPU_CXX) $(GPU_LINK) $^ -o $@

$(OBJDIR)/test_frontend: $(OBJDIR)/test_frontend.o $(OBJDIR)/frontend$(IMAGE).o
	$(GPU_CXX) $(GPU_LINK) $^ -o $@

test-frontend: $(OBJDIR)/test_frontend
	GPUCC_INCLUDE_DIR=$(CURDIR)/include $< tests/c99_torture.c tests/kernel_features_test.c tests/asm_torture.c

test-preprocess: $(OBJDIR)/test_preprocess
	$<
	$< --check-overflow --check-boundary --check-recovery

.PHONY: test-preprocess

test-lexer: $(OBJDIR)/test_lexer
	$<
	$< --check-rounding

test-index: $(OBJDIR)/test_struct_index
	$<
.PHONY: test-lexer test-index test-frontend

ifeq ($(BACKEND),sycl)
$(OBJDIR)/%.image.o: $(OBJDIR)/%.o
	$(GPU_CXX) $(GPU_LINK) -r $< -o $@

PARSERS := $(OBJDIR)/generated
PARSER_SRC := gpu_decl_pass.cuh gpu_func_codegen.cuh gpu_parse_lean.cuh
PARSER_DEPS := $(PARSER_SRC) gpu_ir.cuh gpu_types.cuh gpu_x86_enc.cuh gpu_parser_stack.hpp \
               gpu_typed_const.hpp gpu_softfloat.hpp gpu_sizes.hpp common.cuh
$(addprefix $(PARSERS)/,$(PARSER_SRC)) &: scripts/lower_device_recursion.py $(addprefix src/,$(PARSER_DEPS))
	uv run --no-project python -B $< --out $(PARSERS)

ifeq ($(SYCL_MODE),aot)
# Compile just the two recursive workers in OpenMP device mode. A tiny
# OpenCL C++ entry supplies the kernel ABI for the existing SYCL queue.
XE_TOOLS := $(dir $(realpath $(shell command -v $(ICPX))))compiler
XE_HEADERS := $(addprefix $(XE_DIR)/,gpu_decl_pass.cuh gpu_func_codegen.cuh)
$(XE_HEADERS) &: scripts/lower_device_recursion.py scripts/check_xe_stack.py $(addprefix src/,$(PARSER_DEPS))
	uv run --no-project python -B $< --native --out $(XE_DIR)

$(XE_PARSE): XE_FLAGS := -DGPUCC_ARCH_D_ONLY
$(XE_DECL): src/gpu_decl_worker.hpp src/gpu_xe_signature.hpp src/gpu_xe_init.hpp
$(XE_PARSE): src/gpu_parse_worker.hpp
$(XE_DIR)/%.o: src/xe_worker.cpp src/xe_entry.clcpp src/gpu_xe_device.hpp \
               src/gpu_xe_dispatch.hpp $(XE_HEADERS) Makefile
	mkdir -p $(@D)/$*
	$(ICPX) -std=c++17 -O2 -fiopenmp -fopenmp-targets=spir64 --offload-device-only \
	    -mllvm -switch-to-lookup=false -fno-vectorize -fno-slp-vectorize -c -emit-llvm \
	    -DGPUCC_XE_NATIVE -DGPUCC_SYCL $(XE_FLAGS) -I$(XE_DIR) -Isrc $< -o $(@D)/$*/worker.bc
	$(XE_TOOLS)/clang++ -x clcpp -cl-std=CLC++2021 -target spir64 -emit-llvm -c -O2 \
	    -DGPUCC_ENTRY=gpucc_$* src/xe_entry.clcpp -o $(@D)/$*/entry.bc
	cd $(@D)/$* && $(XE_TOOLS)/llvm-link entry.bc worker.bc -o linked.bc
	cd $(@D)/$* && $(XE_TOOLS)/llvm-spirv --spirv-allow-unknown-intrinsics=llvm.usub.sat \
	    --spirv-ext=+SPV_INTEL_vector_compute linked.bc -o worker.spv
	cd $(@D)/$* && rm -f OCL_*_entry_*.asm && IGC_DumpToCurrentDir=1 IGC_VISAOptions=-output \
	    ocloc compile -device acm-g10 -file worker.spv -spirv_input \
	    -internal_options '-cl-intel-private-memory-minimal-size-per-thread 16384' -o $*.bin
	uv run --no-project python -B scripts/check_xe_stack.py $(@D)/$* --kernel gpucc_$*
	cd $(@D)/$* && objcopy -I binary -O elf64-x86-64 -B i386:x86-64 \
	    --rename-section .data=.rodata,alloc,load,readonly,data,contents \
	    --add-section .note.GNU-stack=/dev/null $*.bin ../$*.o
endif

$(OBJDIR)/sycl_decl.o: $(PARSERS)/gpu_decl_pass.cuh
$(OBJDIR)/sycl_parse.o $(OBJDIR)/sycl_parse_stack.o: $(PARSERS)/gpu_func_codegen.cuh $(PARSERS)/gpu_parse_lean.cuh
$(OBJDIR)/sycl_abc.o: $(PARSERS)/gpu_func_codegen.cuh
$(OBJDIR)/sycl_decl.o $(OBJDIR)/sycl_parse.o $(OBJDIR)/sycl_parse_stack.o $(OBJDIR)/sycl_abc.o: GPU_COMPILE += -I$(PARSERS) -Isrc
CODEGEN := $(addprefix $(OBJDIR)/,$(addsuffix $(IMAGE).o,frontend sycl_decl sycl_parse sycl_parse_stack sycl_lower))

$(OBJDIR)/test_decl: $(OBJDIR)/test_decl.o $(OBJDIR)/frontend$(IMAGE).o $(OBJDIR)/sycl_decl$(IMAGE).o $(XE_DECL)
	$(GPU_CXX) $(GPU_LINK) $^ $(XE_LIBS) -o $@

test-decl: $(OBJDIR)/test_decl
	$<

$(OBJDIR)/test_codegen: $(OBJDIR)/test_codegen.o $(CODEGEN) $(XE_DECL) $(XE_PARSE)
	$(GPU_CXX) $(GPU_LINK) $^ $(XE_LIBS) -o $@

$(OBJDIR)/test_elf: $(OBJDIR)/test_elf.o $(OBJDIR)/sycl_elf$(IMAGE).o
	$(GPU_CXX) $(GPU_LINK) $^ -o $@

test-elf: $(OBJDIR)/test_elf
	$<

test-codegen: $(OBJDIR)/test_codegen
	$<

.PHONY: test-decl test-codegen test-elf

$(OBJDIR)/test_%.o: tests/test_%.cpp Makefile | $(OBJDIR)
	$(GPU_CXX) $(GPU_COMPILE) -Isrc -MMD -MP -c $< -o $@

test-vfs: $(OBJDIR)/test_vfs
	$<

test-finalizer: $(OBJDIR)/test_finalizer
	$<

INFRA_TESTS := $(addprefix $(OBJDIR)/test_,runtime collectives algorithms parser_stack type_traversal pch_clone reach ir post_ir host_asm_emit)
test-infra: $(INFRA_TESTS)
	@set -e; for t in $^; do echo "==> $$t"; "$$t"; done

test-softfloat: $(OBJDIR)/test_softfloat
	$<

test-sycl-stages: test-infra test-softfloat test-vfs test-finalizer test-preprocess test-lexer test-index test-frontend test-decl test-codegen test-elf
test: test-infra test-softfloat test-vfs test-finalizer test-preprocess test-lexer test-index
.PHONY: test-infra test-softfloat test-vfs test-finalizer test-sycl-stages
endif

.SECONDARY:
-include $(wildcard $(OBJDIR)/*.d)

test: all
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> All test suites passed!"

clean:
	rm -rf build/sycl build/cuda
	rm -f build/*.o build/gpucc build/gpucc-client build/test_*

.PHONY: all test test-daemon-security clean FORCE
