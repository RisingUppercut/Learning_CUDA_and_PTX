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

## chap4 done except exer
- This feature is referred
to independent thread scheduling. Interested readers are referred to
the whitepaper on the Volta V100 architecture [3]
for details. An
important implication of independent thread scheduling is that one
cannot assume that the threads of the warp reconverge after the
divergent execution paths are executed. Therefore, if all threads in a
warp must complete a phase of their execution before any of them can
move on, one must use a warp-level barrier synchronization primitive
such as to ensure correctness.
- Note that the performance impact of boundary condition control
divergence decreases as the size of the vectors being processed
increases. For a vector length of 100, one of the four warps will have
control divergence, which can have significant impact on performance.
For a vector size of 1000, only one out of the 32 warps will have
control divergence. That is, control divergence will affect only about
3% of the execution time. Even if it doubles the execution time of the
warp, the net impact to the total execution time will be about 3%.
Obviously, if the vector length is 10,000 or more, only one of the 313
warps will have control divergence. The impact of control divergence
will be much less than 1%!
-  With enough warps around, the hardware will
likely find a warp to execute at any point in time, thus making full use
of the execution hardware while instructions of some warps wait for
the results of these long latency operations. The selection of warps
ready for execution does not introduce any idle or wasted time into the
execution timeline, which is referred to as zero-overhead thread
scheduling (see “Threads, Context-switching, and Zero-overhead
Scheduling” sidebar).

- Zero-overhead scheduling refers to the GPU's ability to put a warp
that needs to wait for a long-latency instruction result to sleep and
activate a warp that is ready to go without introducing any extra idle
cycles in the processing units. Context switching on traditional CPUs
incurs such idle cycles because switching the execution from one
thread to another requires saving the execution state (such as
register contents of the out-going thread) to memory and loading the
execution state of the incoming thread from memory. GPU SMs
achieves zero-overhead scheduling by holding all the execution
states for the assigned warps in the hardware registers so there is no
need to save and restore states when switching from one warp to
another

- For latency tolerance to be effective, it is desirable for an SM to have
many more threads assigned to it than what can be simultaneously
supported
with its execution resources to maximize the chance of finding a warp
that is ready to execute at any point in time. For example, in a Hopper
H100 GPU, an SM has 128 streaming processors but can have up to
2048 threads assigned to it at the same time. Thus, the SM can have
up to 16 times more threads assigned to it than its streaming
processors can support at any given clock cycle. This oversubscription
of threads to SMs is essential for latency tolerance. It increases the
chance of finding another warp to execute when a currently executing
warp encounters a long-latency operation

- One does, however, need to be aware of the potential impact of
register resource limitations on occupancy. For example, the H100
GPU allows a maximum of 65,536 registers per SM. To run at full
occupancy, each SM needs enough registers for 2048 threads which
means that each thread should not use more than (65,536
registers)/(2048 threads) = 32 registers per thread. If, for example, a
kernel uses 64 registers per thread, the maximum number of threads
that can be supported with 65,536 registers is 1024 threads. In this
case, the kernel cannot run with full occupancy regardless of what the
block size is set to be. Instead, the occupancy will be at most 50%. In
some cases, the compiler may perform register spilling to reduce the
register requirement per thread and thus elevate the level of
occupancy. This, however, is typically at the cost of increased
execution time for the threads to access the spilled register values from
memory and may cause the total execution time of the grid to increase.
A similar occupancy analysis is done for the shared memory resource
in 5

- Assume that a programmer implements a kernel that uses 31
registers per thread and configures it with 512 threads per block. In
this case, the SM will have (2048 threads)/(512 threads/block) = 4
blocks running simultaneously. These threads will use a total of (2048
threads)×(31 registers/thread) = 63,488 registers which is less than
the 65,536 register limit. Now assume that the programmer declares
another two automatic variables in the kernel that bumps the number
of registers used by each thread to 33. The number of registers
required by 2048 threads is now 67,584 registers, which exceeds the
register limit. The CUDA runtime system may deal with this situation
by assigning only 3 blocks to each SM instead of 4, thus reducing the
number of registers required to 50,688 registers. This, however,
reduces the number of threads running on an SM from 2048 to 1536.
That is, by using two extra automatic variables, the program saw a
reduction in occupancy from 100% to 75%. This is sometimes referred
to as a “performance cliff” where a slight increase in resource usage
can result in significant reduction in parallelism and performance
achieved [4]

- It should be clear to the reader that the constraints of all the
dynamically partitioned resources interact with each other in a
complex manner. Accurate determination of the number of threads
running in each SM can be difficult. The reader is referred to the
Occupancy Calculator [5]
that calculates the actual number of threads
running on each SM for a particular device implementation given the
usage of resources by a kernel. The Occupancy Calculator is part of the
NVIDIA Nsight Compute profiler [6]
. The application host code can
also call the CUDA Occupancy API functions such as 
to
determine the occupancy of a kernel when called with a grid
configuration on the GPU being used

## chap6
- In fact, the impact of uncoalesced stores can
be more severe than the impact of uncoalesced loads. The reason is
that uncoalesced stores generate partial store operations that perform
read-modify-write accesses, which could require more memory
bandwidth on GPUs with error correcting code (ECC) enabled.
The main advantage of coalescing memory accesses is that it reduces
global memory traffic by combining multiple memory accesses into a
single access
- Using vector loads and stores reduces the instruction execution
overhead associated with accessing global memory, allowing the
memory bandwidth to be utilized more efficiently. In Fig. 6.12
vector load instructions (lines 03-04) replace eight scalar load
, two
instructions, reducing the instruction execution overhead for loading
the same amount of data by 75%. Vector loads and stores are also
important in situations where kernels cannot execute at full
occupancy, allowing such kernels to still be able to issue enough
concurrent memory accesses to tolerate memory latency and fully
utilize the memory bandwidth. We will see an example of such a
situation in Chapter 15
.

# TODO
- **Cudaprogrammingguide 4.12 B feature** : Cluster Launch Control is a feature introduced in the NVIDIA Blackwell GPU architecture (compute capability 10.0) that aims to combine the benefits of the previous two approaches. It provides developers with more control over thread block scheduling by allowing them to cancel thread blocks or thread block clusters. This mechanism enables work stealing. Work stealing is a dynamic load-balancing technique in parallel computing where idle processors actively “steal” tasks from the work queues of busy processors, rather than wait for work to be assigned.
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

