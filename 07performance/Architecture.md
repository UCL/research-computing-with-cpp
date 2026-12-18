---
title: Architecture
---

# Introductory CPU Architecture

CPUs have become extremely complex over the years, boasting an every increasing set of features designed to make processing more efficient. For most programming purposes though, we can retain a fairly straightforward model of how a CPU works, and continue to work a high level with the real hardware mostly abstracted away. This is not just a hand-waving away of complexity however: CPUs provide an _instruction set architecture_ (ISA), which essentially provides an abstract model for how the CPU will behave when provided with particular instructions. Different x86 processors may have different hardware implementations, whilst still providing the same ISA, and therefore still producing the same results with the same instructions. It is analagous to the relationship between C++ code and compiled machine code: the compiler provides guarantees about the behaviour of machine code based on the provided C++ program, but different compilers may implement it slightly differently or implement different optimisations. 

## Register Machines

The abstract model of the CPU is a kind of _register machine_; for our purposes a register can be thought of as a special location on the CPU where machine operations can be performed on data. (A CPU will generally have many registers!) For simplicity, we will being with the _load-store architecture_. 

In a load-store architecture, in order to operate on some data in memory, that data has to be copied from memory into a register. For two numbers to be added, for example, each number is moved into a separate register, a machine instruction is executed on the pair of registers, and then the result can be stored in memory again. Here is an example using x86:

```
mov rax, [num1]     ; Load num1 from memory into register rax
mov rbx, [num2]     ; Load num2 from memory into register rbx
add rax, rbx        ; Add rbx to rax, storing the result in rax
mov [result], rax   ; Store the result back into memory
```

and using ARM:

```
adr x3, num1        // Get address of num1
adr x4, num2        // Get address of num2
adr x5, result      // Get address of result
ldr x0, [x3]        // load value at address held in register x3 into register x0
ldr x1, [x4]        // load value at address held in x4 into x1
add x2, x0, x1      // Add x0 and x1, storing the result in x2
str x2, [x5]        // Store the result back into memory using address in x5
```

There are some differences between the x86 and ARM machine code, but the idea is generally the same. ARM doesn't allow symbolic addressing in the way that x86 does but needs to have the address in a register, so there are separate adressing commands in the ARM example.

Different registers can have different sizes. An important feature of modern CPUs is the presence of vector registers, also known as SIMD registers, which are particularly wide. These are typically 128 or 256 bits (four floats or eight floats) wide, although they can be even larger. These registers allow you to load multiple pieces of data into a register, and perform the same operation on all of them. As an example, we can add four floats in a 128 bit register using these instructions on x86:

```
movups xmm0, [num1]       ; Load four floats from num1 into xmm0
movups xmm1, [num2]       ; Load four floats from num2 into xmm1
addps xmm0, xmm1          ; Add four pairs of floats, storing results in xmm0
movups [result], xmm0     ; Store four resulting floats in memory
```

and these on ARM:

```
adr x3, num1              // Get address of num1
adr x4, num2              // Get address of num2
adr x5, result            // Get address of result
ldr q0, [x3]              // Load four floats into 128-bit SIMD register
ldr q1, [x4]              // Load four floats into 128-bit SIMD register
fadd v2.4s, v0.4s, v1.4s  // Add four pairs of floats, storing results in v2
str q2, [x5]              // Store four resulting floats in memory
```

### Aside: Register-Memory Model

The x86 architecture uses a register-memory model, which allows the second operand of an operation like `add` to be a memory address without an explicit `mov` operation to place the value into a register. This additional functionality does not affect the properties that we will study in this course, but is worth knowing if you want to inspect the assembly code explicitly. 

```
mov rax, [num1]
add rax, [num2]     ; Add directly from memory
mov [result], rax
```

Note that this difference is in the ISA, and the actual CPU hardware can execute this in any way that preserves the meaning, including breaking it down into load and add operations. A difference in what is permissible to write as assembly / machine code does not necessarily mean a difference in the exact hardware operation, and one should not assume that because the x86 example can be written more succinctly that it must be faster than the ARM example. 

## Some Hardware Optimisations Worth Knowing

The CPU needs to behave according to its ISA, but the exact way that your code executes on a given CPU can differ from a literal line-by-line reading of the machine code as a result of a number of optimisations built in at the hardware level. Some of the most common that are worth being aware of are:

- Branch prediction: the CPU may predict which way a conditional statement will turn out and start executing one branch before the condition has been evaluated and checked. If it gets the prediction right it can just keep going, but if it got it wrong it will have to roll back and follow the correct branch. This often helps save time in things like loops, where a condition (are we at the end of the loop?) can be checked many thousands of times or more and is only true once. 
- Out of order execution: the CPU can execute machine code statements in a different order than they are written to make better use of resources provided it doesn't violate semantics.
- Register renaming: most CPUs will have _more_ physical registers than you can refer to in the ISA. The CPU dynamically manages to which physical registers to map a given _architectural register_ (that's a named register in the ISA, like `rax` or `xmm0`), while maintaining the properties of the program. This can remove false dependencies betwen instructions which in the machine code operate one the same register, and facilitates speculative execution (since additional registers can be required to maintain the original machine state in case of a roll back). 
- Memory prefetching: the CPU may predict patterns in memory access in your program and fetch memory into the cache before they are requested, whilst other operations are being performed. This can hide memory latency. 
- Store buffering: the CPU may continue to execute other commands after a store operation before the data has made it through all levels of memory hierarchy, again to hide memory latency. 

It is worth noting here that ISAs generally make relatively weak guarantees in terms of when memory operations become visible to other threads, and that CPU execution reordering on separate threads can sometimes lead to behaviours that seem counter-intuitive if your idea of program execution is too rigid. This is why some classic concurrent algorithms like Peterson's algorithm, which assumes stronger memory ordering guarantees (sequential consistency) than offered by most modern CPUs, can fail in multi-threaded environments on some CPUs where it succeeds on others. 

We'll see next week how concurrent memory access in the load-store register machine model can lead to data races in multi-threaded environments, but as we've seen from the above there are many more features of the CPU that can affect the results of parallelised program execution. It is important as you continue in your career to remain aware of changes to CPU architectures that may affect the execution of your code, and what guarantees your ISA actually makes. 