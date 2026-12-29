CC := gcc
BACKEND ?= sycl
SYCL_MODE ?= aot

.DEFAULT_GOAL := all

ifeq ($(BACKEND),sycl)
ICPX ?= $(or $(shell command -v icpx 2>/dev/null),$(firstword $(wildcard /opt/intel/oneapi/compiler/latest/bin/icpx $(HOME)/intel/oneapi/compiler/latest/bin/icpx)),icpx)
OBJDIR := build/sycl/$(SYCL_MODE)
SYCL_FLAGS := -std=c++17 -O2 -fsycl -fsycl-device-code-split=per_source
ifeq ($(SYCL_MODE),aot)
SYCL_FLAGS += -fsycl-targets=spir64_gen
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
DEVICE_UNITS := sycl_decl sycl_parse sycl_lower sycl_elf sycl_assembly sycl_abc
OBJS += $(addprefix $(OBJDIR)/,$(addsuffix $(IMAGE).o,$(DEVICE_UNITS)) sycl_backend.o)
endif

all: build/gpucc build/gpucc-client

build $(OBJDIR):
	mkdir -p $@

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

$(OBJDIR)/%.o: src/%.cu Makefile | $(OBJDIR)
	$(GPU_CXX) $(GPU_COMPILE) -MMD -MP -c $< -o $@

$(OBJDIR)/gpucc: $(OBJS)
	$(GPU_CXX) $(GPU_LINK) $^ -o $@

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

$(OBJDIR)/sycl_decl.o: $(PARSERS)/gpu_decl_pass.cuh
$(OBJDIR)/sycl_parse.o: $(PARSERS)/gpu_func_codegen.cuh $(PARSERS)/gpu_parse_lean.cuh
$(OBJDIR)/sycl_abc.o: $(PARSERS)/gpu_func_codegen.cuh
$(OBJDIR)/sycl_decl.o $(OBJDIR)/sycl_parse.o $(OBJDIR)/sycl_abc.o: GPU_COMPILE += -I$(PARSERS) -Isrc
CODEGEN := $(addprefix $(OBJDIR)/,$(addsuffix $(IMAGE).o,frontend sycl_decl sycl_parse sycl_lower))

$(OBJDIR)/test_decl: $(OBJDIR)/test_decl.o $(OBJDIR)/frontend$(IMAGE).o $(OBJDIR)/sycl_decl$(IMAGE).o
	$(GPU_CXX) $(GPU_LINK) $^ -o $@

test-decl: $(OBJDIR)/test_decl
	$<

$(OBJDIR)/test_codegen: $(OBJDIR)/test_codegen.o $(CODEGEN)
	$(GPU_CXX) $(GPU_LINK) $^ -o $@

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

INFRA_TESTS := $(addprefix $(OBJDIR)/test_,runtime collectives algorithms parser_stack type_traversal pch_clone reach ir post_ir)
test-infra: $(INFRA_TESTS)
	@set -e; for t in $^; do echo "==> $$t"; "$$t"; done

test-softfloat: $(OBJDIR)/test_softfloat
	$<

test-sycl-stages: test-infra test-softfloat test-vfs test-preprocess test-lexer test-index test-frontend test-decl test-codegen test-elf
test: test-infra test-softfloat test-vfs test-preprocess test-lexer test-index
.PHONY: test-infra test-softfloat test-vfs test-sycl-stages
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

.PHONY: all test clean FORCE
