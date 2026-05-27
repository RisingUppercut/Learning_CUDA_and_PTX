# PMPP 5th
## chap1 done
- cpu is latency-oriented, while Gpu is throughput-oriented.

## chap2 done
- Data parallelism refers to the phenomenon that the computations to
be performed on different parts of a dataset can be done
independently of each other and thus can be done in parallel with each
other
- 2.2 threads: CUDA programmers can assume that these
threads take very few clock cycles to generate and schedule due to
efficient hardware support. This assumption contrasts with
traditional CPU threads that typically take thousands of clock cycles
to generate and schedule.

## chap3 done excepct exers
- threadIdx.y is along the row, .x is along the col ?
- for dynamically allcocted array: However, the C++ standard that
CUDA C++ is based on requires the number of columns in  to be
known at compile time for  to be accessed as a 2D array.
Unfortunately, this information is not known at compile time for
dynamically allocated arrays. In fact, part of the reason why one uses
dynamically allocated arrays is to allow the sizes and dimensions of
these arrays to vary according to the data size at run time. Thus, the
information on the number of columns in a dynamically allocated two
dimensional array is not known at compile time by design. As a result,
programmers need to explicitly linearize, or “flatten”, a dynamically
allocated two-dimensional array into an equivalent one-dimensional
array in the current CUDA C++. **TODO: tile api in v13.3**
- The total size of a block in current CUDA systems is limited to 1024
threads. These threads can be distributed across the three dimensions
in any way as long as the total number of threads does not exceed
1024.
The grid in Fig. 3.1
consists of four blocks organized into a 2×2 array.
Each block is labeled with ( , ). For example,
Block (1,0) has =1 and =0. Note that the
ordering of the block and thread labels is such that highest dimension
comes first. This notation uses a reverse ordering of that used in the
code for setting configuration parameters where the lowest dimension
comes first. This reversed ordering for labeling blocks works better
when we illustrate the mapping of thread coordinates into data
indexes in accessing multidimensional data. **why?**

# TODO
- what the max number of blocks in a grid ?
- why no need to sync before copy back to host after calling kernel? 
- check error handling in cuda programming guide 
- is SPMD programming style a good abstraction for writing high performance code ? (read ispc blog)
- Since all functions are host functions by default, the reader may
wonder why the  keyword is needed. In some cases, a
programmer may want a function to be available on both the host and
the device. Labeling the function with the  keyword
makes the function available only on the device. To make it available
on both, one can use both the  and  keywords
together in a function declaration. This combination tells the
compilation system to generate two versions of object code for the
same function. One is executed on the host and can only be called from
a host function. The other is executed on the device and can only be
called from a device or kernel function. This capability supports a
common use case when the same function source code can be
recompiled to generate a device version. Many user library functions
will likely fall into this category.
- Note that all the thread blocks operate on different
parts of the vectors. They can be executed in any arbitrary order.
Programmers must not make any assumptions regarding execution
order. A small GPU with a small amount of execution resources may
execute only one or two of these thread blocks in parallel. A larger
GPU may execute 128 or 256 blocks in parallel. This gives CUDA
kernels scalability in execution speed with hardware. That is, the same
code runs at lower speed on small GPUs and higher speed on larger
GPUs. We revisit this point in Chapter 4
. 

