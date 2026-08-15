# News
- rank 1 on GPUMODE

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

## chap5 except exer 
-  CUDA variables declared into the local memory are
actually placed in global memory and have similar access latency, but
are not shared across threads.
- Each thread has its own section of
global memory that it uses as its own private local memory where it
places its local variables and data that cannot be allocated in registers.
Such variables and data include statically allocated arrays, spilled
registers, and other elements of the thread's call stack. However,
statically allocated arrays that have small and constant size and are
accessed only with constant indices can be allocated into registers (see
Chapter 6
for details)
- The different design objectives across the CPUs and GPUs result in
different register architectures. As we saw in Chapter 4, when CPUs
context switch between different threads, they save the registers of
the outgoing thread to memory and restore the registers of the
incoming thread from memory. In contrast, GPUs achieve zero
overhead scheduling by keeping the registers of all the threads that
are scheduled on the processing block in the processing block's
register file. This way, switching between warps of threads is
instantaneous because the registers of the incoming threads are
already in the register file. Consequently, GPU register files need to
be substantially larger than CPU register files.

- Shared memory in Fig. 5.1 is another type of on-chip memory.
Data that resides in shared memory can also be accessed at a high
speed relative to global memory, though not as fast as registers.
Shared memory is allocated to thread blocks; all threads in a block can
access shared-memory variables declared for the block. Shared
memory is an efficient means for threads in the same block to
cooperate by sharing their input data and intermediate results

- In a typical device,
the aggregated access bandwidth of all the register files across all the
SMs is at least two orders of magnitude higher than that of the global
memory. Furthermore, whenever a variable is stored in a register, its
accesses no longer consume off-chip global memory bandwidth. This
will be reflected as an increased compute-to-global-memory-access
ratio

- Finally, there is yet another subtle reason why placing an operand
value in registers is preferable. In modern computers, the energy
consumed for
accessing a value from the register file is at least an order of magnitude
lower than for accessing a value from the global memory. Accessing a
value from registers has a tremendous advantage in energy efficiency
over accessing the value from the global memory. We will look at more
details of the speed and energy difference in accessing these two
hardware structures in modern computers soon. On the other hand, as
we will soon learn, the number of registers available to each thread is
quite limited in today's GPUs. As we have seen in Chapter 4
, the
occupancy achieved for an application can be reduced if the register
usage exceeds the limit for full-occupancy scenarios. Therefore, we
also need to avoid oversubscribing to this limited resource whenever
possible.

- Note also that Mds and Nds are re-used across phases. In each
phase, the same Mds and Nds are reused to hold the subset of M and
N elements used in the phase. This allows a much smaller shared
memory to serve most of the accesses to global memory. This is
because each phase focuses on a small subset of the input matrix
elements. Such focused access behavior is called locality. When an
algorithm exhibits locality, there is an opportunity to use small, high
speed memories to serve most of the accesses and remove these
accesses from the global memory. Locality is as important for
achieving high-performance in multi-core CPUs as in many-thread
GPUs. We will return to the concept of locality in Chapter 6
.

- Note that tiling as an optimization does not only refer to placing
frequently accessed subset of data in shared memory. It is a general
optimization that refers to placing frequently accessed subset of data
in a memory that is faster than where the data previously resides. In
our tiled matrix multiplication example, we tiled the and  matrices
in shared memory because the same data elements are repeatedly
accessed by different threads in the same block. However, we also
applied tiling to the  matrix. Since the same element of  is repeatedly
accessed by the same thread, we placed it in a register ( ) and
repeatedly accessed it from the register. We refer to this kind of tiling
as register tiling. In this particular example, the application of register
tiling seems trivial. We will see less trivial examples of register tiling in
Chapter 8
, Chapter 11
, and Chapter 15

- the effectiveness of tiling at improving the throughput of matrix
multiplication in particular, and applications in general, is not unique
to GPUs. There is a long history of applying tiling (or blocking)
techniques to improve performance on CPUs by ensuring that the data
reused by a CPU thread within a particular time window will be found
in the cache. One key difference is that tiling techniques on CPUs rely
on the CPU cache to keep reused data on-chip implicitly, whereas
tiling techniques on GPUs use shared memory and registers explicitly
to keep the data on-chip. The reason is that a CPU core typically runs
one or two threads at a time, so a thread can rely on the cache keeping
recently used data around. In contrast, a GPU SM runs many threads
simultaneously to be able to hide latency. These threads may compete
for cache slots which makes the GPU cache less reliable, necessitating
the use of shared memory for important data that is to be reused.

- We can enable dynamic adjustment of the shared memory size with
a different style of declaration in CUDA by adding the  keyword
in front of the shared memory declaration and omitting the size of the
array in the declaration. Based on this style, the declarations for 
and  need to be merged into one dynamically allocated array as
follows:
extern __shared__ Mds_Nds[];At run time, when we call the kernel, we can dynamically configure
the amount of shared memory to be used for each block as a third
configuration parameter to the kernel call. For example, the revised
kernel could be launched with the following statements:
size_t size = ...;        
matrixMulKernel <<< dimGrid, dimBlock, size >>>
- although we introduced tiled algorithms in the context of CUDA
programming for GPUs, it is an effective strategy for achieving high
performance in virtually all types of parallel computing systems. The
reason is that an application must exhibit locality in data access to
make effective use of high-speed memories in these systems. For
example, in a multi-core CPU system, data locality allows an
application to effectively use on-chip data caches to reduce memory
access latency and achieve high performance. These on-chip data
caches are also of limited size and require the computation to exhibit
locality. Therefore, the reader will also find the tiled algorithm useful
when developing a parallel application for other types of parallel
computing systems using other programming models.


## chap6 done except exer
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

- The disadvantage of parallelizing work at the finest granularity
comes when there is an overhead associated with parallelizing that
work. This overhead can take many forms such as redundant loading
of data by different thread blocks, redundant work, synchronization
overhead, instruction execution overhead, and others. When the
threads are executed in parallel by the hardware, this parallelization
overhead is often worth incurring. However, if the hardware ends up
serializing the work due to insufficient resources, then the overhead
has been incurred unnecessarily. In this case, it is better for the
programmer to partially serialize the work and reduce the overhead of
parallelization. This can be done by assigning each thread multiple
units of work, which is often referred to as thread coarsening.

- We refer to the number of units of work that the thread is assigned
to perform as the coarsening factor. The following code shows how
thread coarsening could be applied to the previous code example with
a coarsening factor of 4:
unsigned int iStart = 4*(blockIdx.x*blockDim.x +
threadIdx.x);         
for(unsigned int c = 0; c < 4; ++c) {
unsigned int i = iStart + c;
foo(i);
}

-  However, if there are excess threads and the
hardware serializes them, then it is preferable to serialize the additions
ourselves within the threads as we have done in Fig. 6.12
. Serializing
multiple additions in a single thread enables us to combine the
memory accesses into vector loads and stores, thereby reducing the
instruction execution overhead associated with accessing memory

- Thread coarsening is a powerful optimization that can result in
substantial performance improvement for many applications. It is an
optimization that is commonly applied, and that we will see recur in
many chapters. However, there are several pitfalls to avoid when
applying thread coarsening. 
  - The first pitfall is that one must be careful not to apply the optimization
  when it is unnecessary. Recall that thread coarsening is beneficial if
  there is an overhead incurred when parallelizing a computation. Not
  all computations exhibit such an overhead. For some computations,
  threads operate completely independently without any coordination or
  sharing of data. Applying thread coarsening to such computations is
  not expected to make a substantial performance difference.
  - The second pitfall to avoid when applying thread coarsening is not
  to apply too much coarsening such that the hardware resources
  become underutilized. Recall that exposing as much parallelism as
  possible to the hardware enables transparent scalability. It provides
  the hardware with the flexibility of parallelizing or serializing work
  depending on the amount of execution resources it has. When
  programmers coarsen threads, they reduce the amount of parallelism
  exposed to the hardware. If the coarsening factor is too high, not
  enough parallelism will be exposed to the hardware resulting in some
  parallel execution resources being unutilized.
  -  Programmers
  should also be careful to pick a coarsening factor that does not result
  in partial waves. For example, if an uncoarsened kernel that has 1584
  blocks runs on a GPU that can execute 264 blocks simultaneously, the
  kernel would have 6 waves that fully utilize the GPU. If the threads in
  this kernel are coarsening by a factor of 4, then the kernel would have
  396 blocks or 1.5 waves. Hence, after the first full wave completes, the
  second partial wave underutilizes the GPU resources and has a tail
  effect as discussed in Chapter 4
  .
  - In practice, different devices have different amounts of execution
  resources, so the best coarsening factor is usually device-specific and
  dataset-specific and needs to be retuned for different devices and
  datasets. Hence, when thread coarsening is applied, scalability
  becomes less transparent. That is, the kernel may need to be
  recompiled from one generation of GPU to another generation using a
  different coarsening factor to achieve the best possible level of
  performance.
  - The third pitfall to avoid when applying thread coarsening is not to
    increase resource consumption to the extent that it substantially
    reduces occupancy and hurts performance. Depending on the kernel,
    thread coarsening may require using more registers per thread or
    more shared memory per thread block because the thread and thread
    block are responsible for performing more work. In such cases, if
    programmers use too many registers or too much shared memory, the
    occupancy can be reduced. The programmer must be careful that the
    performance penalty from reducing occupancy is not more
    detrimental than the performance benefit that thread coarsening may
    offer

- Loop unrolling is an optimization that transforms a loop by
replicating the body of the loop by some factor and reducing the
number of loop iterations by the same factor. For example, consider
the following loop
- There are two advantages of loop unrolling that relate to tolerating
latency. The first advantage of loop unrolling is that by reducing the
number of loop iterations, the number of branch instructions is
reduced. While CPUs have sophisticated branch prediction to reduce
the latency of branch instructions, GPUs do not have such
sophisticated branch prediction. When a GPU thread encounters a
branch instruction, it stalls until the outcome of the branch is resolved.
Such stalls are reduced when the number of branch instructions is
reduced by loop unrolling
- The second advantage of loop unrolling is that it exposes more
independent instructions that can be reordered to avoid stalling. In
our example, if  depends on , then when a thread executes 
, it needs to stall and wait for  to complete before it can
execute . Alternatively, if we have other operations that we can
perform that do not need to wait for , we can place those
operations in between  and  to avoid having to stall. In our
example, if  is independent of  and , then the body
of the unrolled loop can be further transformed as follows:
for(unsigned int i = 0; i < 16; i += 4) {         
        A(i)
        A(i + 1)
        A(i + 2)
        A(i + 3)
        B(i)
        B(i + 1)
        B(i + 2)
        B(i + 3)
    }
In this case, moving , , and  in between 
 and  ensures that the thread has plenty of instructions to
execute while waiting for  to finish so it can execute .
Reordering instructions in such a way to avoid stalling is part of an
important optimization called instruction scheduling.

- In this code, each thread is responsible for processing some variable 
 which is placed in a register. If we apply thread coarsening to this
code, each thread will be responsible for multiple 's. The code after
coarsening can be written as follows (assuming a coarsening factor of
four):
int x[4];        
    for(unsigned int c = 0; c < 4; ++c) {
        foo(x[c]);
    }
However, recall from Chapter 5 that local arrays such as  are
placed in global memory by default. It is necessary to place arrays in
memory so that they can be accessed with a variable index, as is done
with the access . Unfortunately, placing  in global memory
can introduce memory access overhead that outweighs the benefits of
thread coarsening. However, the thread coarsening loop has a small
and constant loop bound (which is typical of thread coarsening loops)
so it can be fully unrolled. In this case, the code with the fully unrolled
coarsening loop would look as follows:
int x[4];        
    foo(x[0]);
    foo(x[1]);
    foo(x[2]);
    foo(x[3]);
Since all accesses to the local array  have constant indices after
unrolling, as opposed to variable indices, the compiler can promote
the local array  from memory to registers. Hence, not only does loop
unrolling reduce branches and expose more instructions for
scheduling, it also exposes opportunities for propagating constants
and promoting variables from memory to registers for more efficient
access

- We have seen in Section 6.8
that different optimizations target
different aspects of performance. Hence, when deciding which
optimization to apply to a specific kernel, it is important to first
understand what resource is limiting the performance of that kernel.
The resource that limits the performance of a kernel is often referred
to as a performance bottleneck. Optimizations typically use more of
one resource to reduce the burden on another resource. If the
optimization applied does not target the bottleneck resource, one may
not see any benefit from the optimization. Worse yet, if the
optimization applied uses more of the bottleneck resource, the
optimization may even hurt performance.
- An important skill is knowing when to stop the iterative
optimization process because the kernel's performance can no longer
be further improved. In Chapter 5
, the roofline model was discussed
as means for assessing how far a kernel's performance is from the
hardware limit. By estimating how many computations a kernel
performs and how much data it accesses from memory, the kernel's
computational intensity can be derived to infer whether the kernel is
compute-bound or memory-bound. After that, the kernel's actual
resource utilization reported by the profiler can be compared to the
hardware's limit using the roofline model. A kernel that is close to the
hardware limit has little room for further optimization. On the other
hand, a kernel that has not reached the hardware limit can likely be
further optimized

## chap7 done except exer
- There is another way to place the filter weights in constant memory
without declaring a global array variable. The CUDA compiler actually
places kernel parameters in the constant memory as well. Hence, if the
filter weights were passed as kernel parameters, they would also be
placed in constant memory. A concise way of passing the filter weights
as kernel parameters is to place them in a C++ structure and pass the
structure by value. This method would allow the kernel to be called
many times with different filter weights without the need to explicitly
copy these weights every time using . The CUDA
runtime will still need to copy them as part of the kernel launch
process, but the copy operation is done transparently to the
programmer. There is yet another way to leverage the constant nature
of the filter weights to avoid accessing them from the global memory.
If the filter weights do not change across program executions and were
known at compile time, their values could be hard-coded in the code
itself. However, this approach would make the kernel not reusable for
other filter weight values.

- We define an input tile as the collection of input elements that are
needed to calculate the elements in an output tile.

- There are two simple thread organizations for addressing the
discrepancy between the input tile size and the output tile size. The
first one launches thread blocks whose dimension matches that of the
input tiles. This simplifies the loading of the input tiles as each thread
needs to load just one input element. However, since the block
dimension is larger than that of the output tile, some of the threads
need to be disabled during the calculation of output elements. The
second approach launches blocks whose dimension matches that of
the output tiles. On one hand, this second strategy makes the input tile
loading more complex as the threads need to iterate to ensure that all
input tile elements are loaded. On the other hand, it simplifies the
calculation of the output elements since the dimension of the block is
the same as the output tile and there is no need to disable any threads
during the calculation of output elements. We present a kernel based
on the first thread organization and leave the second organization as
an exercise to the reader

- The tiled convolution kernel implemented in Fig. 7.12
has a
number of inefficiencies. Much of the inefficiency has to do with the
fact that the input tile dimensions and block dimensions are larger
than the output tile dimensions because of the loading of halo cells.
The first inefficiency is that the implementation launches threads that
only load data from global memory to shared memory, but do not
participate in the computation stage, thereby wasting compute
resources. While this approach may be beneficial for memory-bound
kernels where having more parallelism when accessing memory is
useful, it may become a drawback in compute-bound kernels where
the resources wasted by the excluded threads are more valuable. The
second inefficiency is that the implementation has output tile
dimensions that are not powers of two in size, which may cause
misaligned memory accesses when storing the final result to the global
memory. Since the maximum size of the thread block (and input tile)
is , the output tile for a  filter is . Hence, the output tiles
stored by each thread block are not perfectly aligned in memory which
can cause some inefficiency when storing them. The third inefficiency
is that supporting larger filter dimensions requires shrinking the
output tile because the size of the input tile cannot be expanded. As we
have seen, shrinking the output tile results in reducing the arithmetic
intensity of the kernel, not to mention exacerbating the two
aforementioned inefficiencies.
To overcome these issues, one could match the block size to the
output tile dimension and have threads iterate to load the larger input
tile to shared memory. This alternative corresponds to the second
thread organization mentioned earlier in this section and left as an
exercise for the reader. Another possibility is to avoid loading the halo
cells to shared memory entirely and rely on the caches for accessing
them quickly. This alternative is introduced in Section 7.、


## chap8 skipped
## chap9 done except exer
- For example, assume a memory system with 64-bit (8-byte) Double
Data Rate DRAM interface per channel, 8 channels, 1 GHz clock
frequency, and typical access latency of 200 cycles. The peak access
throughput of the memory
system is 8 (bytes/transfer)*2 (transfers per clock per channel)* 1 G
(clocks per second) * 8 (Channels) = 128 GB/sec. Assuming each data
accessed is 4 bytes, the system has a peak access throughput of 32 G
data elements per second.
However, when performing atomic operations on a particular
memory location, the highest throughput one can achieve is one
atomic operation every 400 cycles (200 cycles for the read and 200
cycles for the write). This translates into a throughput of 1/400
atomics/clock * 1 G (clocks/second) = 2.5 M atomics/second. This is
dramatically lower than most users expect from a GPU memory
system. Furthermore, the long latency of the sequence of atomic
operations will likely dominate the kernel execution time and can
dramatically lower the execution speed of the kernel.
In practice, not all atomic operations will be performed on a single
memory location. In our image histogram example, the histogram has
256 bins. If the input pixels are uniformly distributed in brightness,
the atomic operations are evenly distributed among the elements.
This would boost the throughput to 256*2.5 M = 640 M atomic
operations per second. In reality, the boost factor tends to be much
lower than the number of intervals in the histogram because the pixels
tend to have biased distribution in brightness. For example, in Fig.
9.1
, we see that pixels in the example image are heavily biased towards
the brighter levels. The heavy contention traffic to update these high
brightness bins will likely cause significant reduction to the achievable
throughput.

- Another approach to improving the throughput of atomic operations is
to alleviate the contention by directing the traffic away from the
heavily contended locations. This can be achieved with a technique
referred to as privatization that is commonly used to address
problems in parallel computing with heavy output interference. The
idea is to replicate highly contended output data structures into
private copies so that each subset of threads can update its private
copy. The benefit is that the private copies can be accessed with much
less contention and often at much lower latency. These private copies
can dramatically increase the throughput for updating the data
structures. The downside is that the private copies need to be merged
into the final output data structure after the computation completes.
One must carefully balance between the level of contention and the
merging cost. Therefore, in massively parallel systems, privatization is
typically done for subsets of threads rather than individual threads

- The second distinction is that the atomic reference has a scope of 
 (line 09), i.e., a block scope instead of a
device scope. In other words, the atomic operations invoked with this
reference only need to be synchronized with other threads in the same
thread
block, not the entire device. Depending on the hardware
implementation of atomic operations, such narrower scope may be
able to achieve shorter latencies and thus higher throughput. This
narrower scope is possible because only threads in the same block
contend on the bins in the block's private histogram

- We have seen that privatization is effective at reducing the contention
of atomic operations, and that storing the privatized histogram in the
shared memory reduces the latency of each atomic operation.
However, the overhead of privatization is the need to initialize private
copies of the histogram and commit these private copies to the public
copy. These initialize and commit operations are done once per thread
block. Hence, the more thread blocks we use, the larger this overhead
is. The overhead is usually worth paying when the thread blocks are
executed in parallel. However, if the number of thread blocks launched
exceeds the number that can be executed simultaneously by the
hardware, the hardware scheduler will serialize these thread blocks. In
this case, the privatization overhead is incurred unnecessarily. **-- i think this is just reuing the thread block allocated before**

- Partitioning data into contiguous segments is conceptually simple
and intuitive. On a CPU, where parallel execution typically involves a
small number of threads, contiguous partitioning is often the best
performing strategy since the sequential access pattern by each thread
makes good use of cache lines. Since each CPU cache typically
supports only a small number of threads, there is little interference in
cache usage by different threads. The data in cache lines, once brought
in for a thread, can be expected to remain for the subsequent accesses.
In contrast, contiguous partitioning on GPUs results in a sub
optimal memory access pattern. As we learned in Chapter 6
, the large
number of simultaneously active threads in an SM typically causes so
much interference in the cache that one cannot expect data to remain
in the cache for all the sequential accesses by a single thread. Instead,
we need to make sure that threads in a warp access consecutive
locations to enable memory coalescing. This observation motivates
interleaved partitioning

## chap10 TODO 10.4

# TODO
- read memory consistency model in cuda guide.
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


# PTX ISA 9.3
- **copy async bulk on blackwell is the same as TMA**
- done readings before 4.4
- skip 4.5.5, 4.5.6, 5.1.3.1, 5.1.6.1-5.1.6.4, 5.1.8
- from 5.2.1, In principle, all variables (aside from predicates) could be declared using only bit-size types, but typed variables enhance program readability and allow for better operand type checking.
- skip 5.3
- in 5.4 Vectors cannot exceed 128-bits in length; for example, .v4 .f64 is not allowed. really? **TODO**
- from 5.5 PTX Tensor instructions treat the tensor data in the global memory as a multi-dimensional structure and treat the data in the shared memory as a linear data.
- skip 5.5.4, 5.5.5, 5.5.6, **note that index calculation of swizzle is not mentioned in ptx guide**
- TODO 5.7 swizzle
- done chap6 until 6.4.2
- skip chap 7
- done chap8 until 8.4, confused about chap8, skipped
- reading chap9, done 9.1 - 9.3, 9.4, skip 9.4.1, done until 9.7(instructions) 
- doing 9.7.9 data-movement-and-conversion-instructions
- from 9.7.9.26.2 The completion of a cp{.reduce}.async.bulk operation is followed by an implicit generic-async proxy fence. 
- from 9.7.9.26.4.1 The 32-bit operand size specifies the amount of memory to be copied, in terms of number of bytes. size must be a multiple of 16. If the value is not a multiple of 16, then the behavior is undefined. The memory range [dstMem, dstMem + size - 1] must not overflow the destination memory space and the memory range [srcMem, srcMem + size - 1] must not overflow the source memory space. Otherwise, the behavior is undefined. The addresses dstMem and srcMem must be aligned to 16 bytes
- initialize method of tensor map： https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-the-tensor-memory-accelerator-tma
**- what exactly is traversal stride in tensor map?? confused  -> I think it is within the bounding box**
- **TODO reproduce basic cp.aync.bulk.tensor(with tensor map) and read sync primitive and tcgen05 instruction doc**
- 
# https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html  
- done until 1.1.2

# unofficial SASS doc: https://gh.evko.io/crucible-notes/ptxas/index.html
# hardware spec (TODO) 
Target architecture

Maximum shared memory size

sm_90a

228 KB

sm_100a, sm_103a

228 KB

sm_110a

228 KB

sm_120a, sm_121a

100 KB