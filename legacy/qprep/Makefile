# Standalone minimal Makefile for legacy Fortran qprep (LGPL-2.1-or-later)

ifeq ($(origin FC),default)
FC := gfortran
endif
FFLAGS ?= -O3 -ffree-line-length-none -fcray-pointer -fall-intrinsics -std=legacy -DG95=1 -w
LDFLAGS ?=

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
DARWIN_SDK := $(shell xcrun --show-sdk-path 2>/dev/null)
ifneq ($(DARWIN_SDK),)
PLATFORM_LDFLAGS := -Wl,-syslibroot,$(DARWIN_SDK)
endif
endif

OBJ_DIR := obj
BIN_DIR := bin
TARGET := $(BIN_DIR)/qprep

# Strict module-dependency order (15 source files only)
SRCS := \
	sizes.f90 \
	misc.f90 \
	nrgy.f90 \
	mpiglob.f90 \
	index.f90 \
	parse.f90 \
	prefs.f90 \
	prmfile.f90 \
	topo.f90 \
	mask.f90 \
	trj.f90 \
	maskmanip.f90 \
	prep.f90 \
	avetr.f90 \
	qprep.f90

OBJS := $(patsubst %.f90,$(OBJ_DIR)/%.o,$(SRCS))

.PHONY: all qprep clean

all: qprep

qprep: $(TARGET)

$(TARGET): $(OBJS) | $(BIN_DIR)
	$(FC) $(FFLAGS) $(PLATFORM_LDFLAGS) $(LDFLAGS) $(OBJS) -o $@

$(OBJ_DIR) $(BIN_DIR):
	mkdir -p $@

$(OBJ_DIR)/%.o: %.f90 | $(OBJ_DIR)
	$(FC) $(FFLAGS) -J$(OBJ_DIR) -I$(OBJ_DIR) -c $< -o $@

# Explicit module dependencies for parallel builds (make -j)
$(OBJ_DIR)/misc.o: $(OBJ_DIR)/sizes.o
$(OBJ_DIR)/nrgy.o: $(OBJ_DIR)/sizes.o
$(OBJ_DIR)/mpiglob.o: $(OBJ_DIR)/sizes.o $(OBJ_DIR)/nrgy.o
$(OBJ_DIR)/parse.o: $(OBJ_DIR)/misc.o
$(OBJ_DIR)/prmfile.o: $(OBJ_DIR)/misc.o $(OBJ_DIR)/mpiglob.o
$(OBJ_DIR)/topo.o: $(OBJ_DIR)/sizes.o $(OBJ_DIR)/misc.o $(OBJ_DIR)/mpiglob.o
$(OBJ_DIR)/mask.o: $(OBJ_DIR)/topo.o
$(OBJ_DIR)/trj.o: $(OBJ_DIR)/mask.o $(OBJ_DIR)/misc.o
$(OBJ_DIR)/maskmanip.o: $(OBJ_DIR)/mask.o $(OBJ_DIR)/misc.o $(OBJ_DIR)/parse.o
$(OBJ_DIR)/prep.o: $(OBJ_DIR)/sizes.o $(OBJ_DIR)/index.o $(OBJ_DIR)/parse.o $(OBJ_DIR)/prefs.o $(OBJ_DIR)/prmfile.o $(OBJ_DIR)/trj.o $(OBJ_DIR)/maskmanip.o
$(OBJ_DIR)/avetr.o: $(OBJ_DIR)/prep.o
$(OBJ_DIR)/qprep.o: $(OBJ_DIR)/prep.o $(OBJ_DIR)/avetr.o

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)
