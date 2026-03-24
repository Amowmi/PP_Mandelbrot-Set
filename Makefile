CC = gcc
CXX = g++
LDLIBS = -lpng
CFLAGS = -lm -O3
# OPTFLAGS = -march=native 
hw2a: CFLAGS += -pthread -ftree-vectorize -mavx512f -march=native 
hw2b: CC = mpicc
hw2b: CXX = mpicxx
hw2b: CFLAGS += -fopenmp -ftree-vectorize -mavx512f -march=native 
CXXFLAGS = $(CFLAGS) 
TARGETS = hw2a hw2b

.PHONY: all
all: $(TARGETS)

.PHONY: clean
clean:
	rm -f $(TARGETS) $(TARGETS:=.o)
