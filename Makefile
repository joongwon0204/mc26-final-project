CXX = mpicc
NVCC = /usr/local/cuda/bin/nvcc
MPI_CFLAGS = $(shell $(CXX) --showme:compile)

CFLAGS = -std=c++17 -O3 -Wall -Wextra -march=native -fopenmp -pthread \
         -I/usr/local/cuda/include -Iinclude $(MPI_CFLAGS)
CUDA_CFLAGS = -std=c++17 -O3 -arch=sm_86 \
              -Xcompiler=-Wall -Xcompiler=-Wextra \
              -Xcompiler=-march=native \
              -Xcompiler=-fopenmp -Xcompiler=-pthread \
              -I/usr/local/cuda/include -Iinclude $(MPI_CFLAGS)
LDFLAGS = -pthread -L/usr/local/cuda/lib64
LDLIBS = -lstdc++ -lcudart -lm -lgomp -lmpi -lmpi_cxx

TARGET = main
CPP_SOURCES = $(wildcard src/*.cpp)
CPP_OBJS = $(patsubst src/%.cpp,obj/%.o,$(CPP_SOURCES))
CU_OBJS = $(patsubst src/%.cu,obj/%.o,$(wildcard src/*.cu))
OBJECTS = $(CPP_OBJS) $(CU_OBJS)

all: $(TARGET)

$(TARGET): $(OBJECTS) | create_obj
	$(CXX) $(CFLAGS) -o $@ $(OBJECTS) $(LDFLAGS) $(LDLIBS)

create_obj:
	mkdir -p obj

obj/main.o: src/main.cpp
	$(NVCC) $(CUDA_CFLAGS) -c -o $@ $<

obj/online_env.o: src/online_env.cpp
	$(NVCC) $(CUDA_CFLAGS) -c -o $@ $<

$(OBJECTS): $(wildcard include/*.h) Makefile | create_obj

obj/%.o: src/%.cpp
	$(CXX) $(CFLAGS) -c -o $@ $<

obj/%.o: src/%.cu
	$(NVCC) $(CUDA_CFLAGS) -c -o $@ $<

clean:
	rm -rf $(TARGET) obj

.PHONY: all clean create_obj
