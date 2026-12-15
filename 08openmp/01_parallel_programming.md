---
title: Parallel Computing Paradigms
---

## Parallel Computing Paradigms

So far in this course we've been writing mostly **sequential** programs, where the code runs from start to finish, each step one after another. We have introduced SIMD instructions (single instruction, multiple data) where CPUs can optimise the application of a single instruction to multiple pieces of data when appropriate. This week we move into the world of MIMD (multiple instructions, multiple data). Modern **multi-core** CPUs are perfectly capable of performing many *different* operations completely independently of one another, i.e. in **parallel**. If we can split up a problem into pieces and run each piece in parallel, we can achieve impressive performance improvements.

## Why do we need parallel programming?

We as researchers turn to parallel computing when our codes either are too slow (even with the best single-core performance) or take up too much memory to fit inside one system's memory space. For a quick motivating example, consider the fastest supercomputer in the world: [Frontier](https://en.wikipedia.org/wiki/Frontier_(supercomputer)). In total it has around 600,000 CPU cores (and several GPUs as well but we'll just consider the CPU power here). Codes tend to only use a fraction of a large supercomputer like this at one time, so let's assume a code is only using 10%: 60,000 cores. If a code runs for a single day on this piece of Frontier, a version of that same code where all computation is done on a single core could run for over 150 years. These kinds of codes rarely run for as short a time as a single day, some simulations taking over a month to complete. You can imagine the insignificant size of problems we could solve if we couldn't use parallel computing.

You might be asking, why not just make CPUs faster and process more data per second. Why do we even need parallelism at all? While CPU clock speeds would increase by nearly a thousand times between the first microprocessor (in the 1970s) and now, and clever tricks inside the CPU allows even more instructions per second to be carried out, the fundamental physics of power and frequency in electronic components limit the processing speed of single-core CPUs. See [Wikipedia on Frequency Scaling](https://en.wikipedia.org/wiki/Frequency_scaling) for more details on power barriers in CPU design.

## What problems can be parallelised?

Let's take a moment now to discuss the kinds of problems that *can* be parallelised. Fundamentally, **only problems that can be split into individual chunks and *processed independently* can be parallelised**. If one piece of computation depends on another, it *cannot* happen in parallel. Some examples of parallel tasks include:

- processing individual cells in a grid-based simulation
- simulating non-interacting particles
- processing orders in a restaurant
- searching for strings in a piece of text
- Monte-Carlo simulations

However, some tasks simply cannot be parallelised:

- all steps in baking a cake
- reading a text in order
- synchronous point to point communications

In essence, if there is a prescribed order to tasks, where one *must* complete before another, it is unlikely that they can be parallelised.

A useful way of revealing the parallelism of problem is to express the dependencies using a directed acyclic graph (DAG), 
as shown below.

![DAG](img/SimpleCircuit.png)

In this dependency graph tasks are represented by labelled boxes (vertices), and dependencies are represented using arraows (directed edges). Task $a$ is the entry point to our computation and has no dependencies. Tasks $b$, $c$, and $d$ all depend on the completion of $a$ but do not depend on each other, and so can be done in parallel. $e$ depends only on $c$ and $d$, so can be computed once those are done even if $b$ is not finished yet. $f$ requires both $b$ and $e$ to be completed. 

The most common places that we will parallelise are _loops_, where the same code is executed many times, often on different elements of an array. Iterations of a loop can be executed in parallel _if they are independent_, i.e. if the calculation of one loop iteration does not depend on the result of any previous iterations. 

## Execution Sequences: Threads and Processes

Computer programs can be understood as a sequences of execution: a series of instructions that our computer needs to execute in order to complete a calculation. For a serial program, we can think of this as just one long list of instructions. To compute in parallel, we need to break our program up into more than one sequence of execution that can happen at the same time. We will consider two different kinds of parallel execution sequences: threads and processes. 

- **Processes** are isolated in the sense that they have **separate memory** allocations; this is called **distributed memory programming**. Because a process cannot directly access the data of another process, processes cannot share information with each other except by a message passing interface. We will use MPI to program this message passing. 
  - A program executing on your computer will generally have its own process. Your computer can run multiple processes (such as running your internet browser and your IDE at the same time) even if it doesn't have multiple CPUs, because the operating system isolates the memory for each process. 
  - Processes can run in parallel to one another, but a process can also itself be parallelised by breaking execution up into multiple threads.
  - Distributed memory programming can apply to a very wide range of circumstances from running separate programs on a single CPU to running widely distributed services like client-server systems operating over the internet. 
- **Threads** allow parallel execution on a single process; every thread on a given process has **shared access** to the memory allocated for that process. This is called **shared memory programming**. Using shared memory resources allows threads to share information with each other without messaging, but also introduces additional risks of interfering with one another's calculations if you're not careful! We will use OpenMP to manage multi-threading and mitigate these risks.
  - It is relatively quick to spawn / close threads compared to processes. A typical scientific computation that we will look at will involve a fixed number of processes for the duration of the program, but those processes will vary the number of thread that they are using. 
  - Sharing information in multithreading can be simpler and efficient since we don't need to construct messages and we don't have the communication overheads. 

### Aside: Task Parallelism

Although the simplest problems often involve multiple processes or threads doing very similar tasks (e.g. the same computation on different parts of the data),  it's worth explicitly addressing the fact that different processes or threads don't need to do identical work. If we need to calculate something of the form:

$y = f(x) + g(x)$

then we can assign the calculation of $f(x)$ and $g(x)$ to separate processes or threads to run concurrently. Then there needs to be some kind of synchronisation (using a barrier or message passing) to bring the results together when they're both finished and calculate $y$. 

This kind of parallelism is called _task parallelism_, and can be extremely useful when optimising your code. This is particularly important when the calculations $f(x)$ and $g(x)$ are not themselves parallelisable (at least not to the extent which exhausts your resources). Then, rather than having resources standing idle, you can calculate them both at the same time. If however, $f(x)$ and $g(x)$ both parallelise well to use up all your resources with good scaling, then you will do just as well to calculate one of them after the other rather than calculating them both concurrently but twice as slowly. 

## Cluster Architecture and Parallel Execution on Hardware

### Basic Structure of an HPC Cluster

The basic model that we need to know is as follows:

- Clusters are composed of _nodes_. 
    - Nodes can communicate with one another through the sending of messages. 
    - The latency associated with message passing may vary depending on the specific structure and connectivity of the nodes. Nodes which are "far apart" in some sense have longer message latency. This factor is difficult to control for unless you are very familiar with your architecture and can control which processes end up on which node, so in general it is not something to worry too much about! 
    - For now we will treat each node as being able to directly communicate with every other node. We can write programs with this assumption because messages can be passed between any two nodes regardless of exact network topology, so this detail is not important unless we are trying to optimise for message passing latency. 
- Nodes can contain multiple _cores_ with shared RAM. 
    - Cores can run independent processes with separate memory spaces (partitioning the shared RAM).
    - Multiple cores can be utilised by a single process with multiple _threads_ and a shared memory approach. In our case this would involve using MPI to spawn and control concurrent processes and using OpenMP to manage threading _within_ a process!
- Threads with shared memory must run on cores within the same node, but processes (which have separate memory) can run on across any nodes or cores.  

![image](img/Simple_Cluster.jpg)

This understanding of clusters is important for requesting resources appropriately on an HPC system, as we need to understand how our problem / solution can fit onto the resources that we have! However, the way that your processes interact can look quite different to the diagram of a cluster above, as separate processes can run inside a single node for example. In general we can gain a lot of understanding about distributed systems without thinking about the actual architecture itself, but focussing instead on the _processes_ and the messages that they send. 

### Targeting Compute Resources with Parallel Techniques

We've been introduced to three conceptual levels of parallel computation: vectorised operations, multi-threading, and parallel communicating processes. These different approaches to parallel computation typically target different resources on our computer or compute cluster.

1. Independent processes typically run on separate _nodes_, which we can think of as esssentially separate computers which can communicate with one another. Nodes typically don't share memory with one another and hence if we want to run a computation on multiple nodes they either need to be independent computations or there needs to be information sharing via message passing: this is precisely the model of parallel processes that we introduced above. On a connected system like a compute cluster we can use MPI to get processes running on separate nodes to communicate with each other.
2. A single node will typically have many cores that share RAM: your own machine will likely have between 4 and 16 cores, and a node on a compute cluster could have dozens more. Since these cores physically share the same pool of memory, the easiest way to exploit the available cores is usually through multi-threading. For an intensive computation that is well divided between threads we usually want as many threads in a process as we have cores on a node. 
3. Although every core shared access to RAM, they effectively work as separate processing units each, and hence each thread running on a different core has access to its own set of registers that can be used independently of the other threads. This means every thread can also vectorise its own calculations through use of its core's SIMD registers. 

Through a combination of distributed memory programming, shared memory programming, and vectorised operations, we can exploit all the forms of parallelism that our typical cluster hardware offers to us. In the next sections we'll look at how to do distributed and shared memory programming in practice. 