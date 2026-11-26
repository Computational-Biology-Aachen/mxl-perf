# Native build of mxlweb-core's f2c-translated Hairer solvers, sources unchanged.
SRC_C := ../../../pkg-js/mxlweb-core/src-c
# scipy's bundled OpenBLAS, so native LSODA uses the linear algebra scipy uses.
BLAS := $(abspath $(wildcard ../.venv/lib/python*/site-packages/scipy.libs/libscipy_openblas-*.so))
LSODA_SRC := lsoda_wrapper.c lsoda/lsoda.c
LSODA_LINK := $(BLAS) -Wl,-rpath,$(dir $(BLAS))
SOURCES := radau5.c dc_decsol.c decsol.c dop853.c dopri5.c solver_common.c libf2c_stubs.c
# mxlweb-core's wrapper now has its own run_lsoda; ours (lsoda_wrapper.c) drives LSODA as
# solve_ivp does, so theirs is compiled apart under another name.
WRAPPER := $(SRC_C)/radau5_wrapper.c
WRAPPER_FLAGS := -Drun_lsoda=mxlweb_run_lsoda -c $(WRAPPER)
BUILD := ../build
OPT ?= -O2
CC := gcc
CFLAGS := -std=gnu17 -fPIC -w -I$(SRC_C) $(OPT)
TAG ?= O2
LIB := $(BUILD)/libhairer-$(TAG).so

$(LIB): $(addprefix $(SRC_C)/,$(SOURCES)) $(WRAPPER) $(LSODA_SRC)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(WRAPPER_FLAGS) -o $@.wrapper.o
	$(CC) $(CFLAGS) -Ilsoda -shared -o $@ $(filter-out $(WRAPPER),$^) $@.wrapper.o $(LSODA_LINK) -lm
	rm -f $@.wrapper.o

.PHONY: clean
clean:
	rm -f $(BUILD)/libhairer-*.so

# Standalone C0/C1 binary: make driver MODEL=<model.c> OUT=<binary>
.PHONY: driver
driver:
	$(CC) -std=gnu17 -g -w -I$(SRC_C) $(OPT) $(WRAPPER_FLAGS) -o $(OUT).wrapper.o
	$(CC) -std=gnu17 -g -w -I$(SRC_C) $(OPT) driver.c count_shim.c $(MODEL) $(addprefix $(SRC_C)/,$(SOURCES)) $(OUT).wrapper.o -Ilsoda $(LSODA_SRC) -o $(OUT) $(LSODA_LINK) -lm
	rm -f $(OUT).wrapper.o

.PHONY: shim
shim: $(BUILD)/shim.so

$(BUILD)/shim.so: count_shim.c
	mkdir -p $(BUILD)
	$(CC) -std=gnu17 -fPIC -shared -O2 $< -o $@

# Math imports for W1b, so a model's exp/pow stay inside wasm.
.PHONY: wasm-math
wasm-math:
	emcc -O2 wasm_math.c -o $(BUILD)/wasm_math.wasm --no-entry -s STANDALONE_WASM=1 -s EXPORTED_FUNCTIONS='["_wm_exp","_wm_log","_wm_sin","_wm_cos","_wm_tan","_wm_asin","_wm_acos","_wm_atan","_wm_sinh","_wm_cosh","_wm_tanh","_wm_asinh","_wm_acosh","_wm_atanh","_wm_pow","_wm_max","_wm_min","_wm_rem","_wm_factorial"]'
