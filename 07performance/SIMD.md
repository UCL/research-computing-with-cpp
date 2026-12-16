---
title: SIMD
---

# Single-Instruction Multiple Data (SIMD) 

Most modern CPUs contain some vector registers which allow multiple variables to loaded into a single register. There are also corresponding machine instructions for things like addition and multiplication, that perform the same operation element-wise for two vector registers. For example, if register `xmm0` holds two values $(a, b)$, and register `xmm1` holds two values $(c, d)$, then a single vector addition operation can calculate $(a+c, b+d)$. Likewise, a single vector multiplication operation can calculate $(ac, bd)$. These vector operations are referred to as SIMD: Single Instruction Multiple Data. They allow us to signficantly speed up calculations where we need to perform identical arithmetic across multiple elements, as is very common in many data processing applications. 

A typical CPU (x86 architecture or ARM) SIMD register will be 128 bits, meaning that it can operate simultaneously on

- 2 x `double` (each 64 bits),
- 4 x `float`  (32 bit),
- 4 x `int`    (32 bit),

although you may also have access to (now or in the future) machines with 256 or 512 bit registers. 

GPU programming is beyond the scope of this course, and GPUs architecture has advanced rapidly in recent years, but they are largely built upon the same idea of SIMD at a much larger data scale. 

## Loading Data into SIMD Registers

A crucial element of SIMD performance on CPUs is that the efficiency of loading data into SIMD registers is very significantly degraded if the data that we are putting into the registers is not contiguous. For example, suppose that we have some integer array $X$ stored in RAM. A 128 bit SIMD register can handle 4 elements of $X$, and it is very efficient to load, for example, $[x_0, x_1, x_2, x_3]$ into a single SIMD register. On the other hand, trying to get $[x_0, x_2, x_4, x_6]$ into a single register would require some data juggling in the registers and ultimately would be much slower. Even loading something like $[x_0, x_1, x_4, x_5]$, where each half is contiguous but the two halves aren't, is much slower than just loading one contiguous block. It's very important therefore, in high performance applications where we want to exploit SIMD, to arrange our data in a way that it is properly ordered for its use in SIMD registers. 

## Data Alignment for SIMD

To get the best performance out of SIMD operations we need to consider data _alignment_. When loading, for example, four `float` values into a 16-byte (128-bit) SIMD register, then we load 16 contiguous bytes in memory. The most efficient loading mechanism doesn't just load 16-byte pieces of memory starting at _any_ address, but rather the view of RAM is broken up into 16-byte sections, and you can load any one of these sections quickly. Loading four floats that crosses one of these boundaries is less efficient than being _aligned_ with these boundaries. Luckily we can align our data with specific boundaries in memory using the following syntax:

```cpp
#include <new>  // this header contains std::align_val_t

// Aligned stack allocations@
//4 floats aligned to 16 byte boundary
alignas(16) float f16[4];

//24 floats aligned to 32 byte boundary. 
alignas(32) float f32[24];

// Algined heap allocations
// four floats aligned to 16-byte boundary
float *x = new (std::align_val_t(16)) float[4];
// four doubles aligned to 32-byte boundary
double *y = new (std::align_val_t(32)) double[4]; 
```

- For 128-bit registers in x86 and ARM processors you want to be aligned with 16-byte boundaries
- For 256-bit registers as in AVX you want to be aligned with 32-byte boundaries. 
    - 32-byte alignment will also work with 128-bit registers, which means it can allow for efficient vectorisation whether or not you have the larger SIMD registers, but is not necessary if you are worried about packing data as densely as possible in memory. 
- In the example above the first value of each array is aligned to the boundary. If we look at `f32`, which contains 24 floats aligned to a 32-byte boundary, then `f32[0]`, `f32[8]`, and `f32[16]` will all be aligned with 32-byte boundaries, because each float is 4-bytes and therefore there are 8 floats to a 32-byte block. This means that we can efficient load the blocks `f32[0] ... f32[7]`, `f32[8] ... f32[15]`, and `f32[16] ... f32[23]` into registers for SIMD operations. 
- We _can_ load unaligned data into registers for SIMD operations, it just isn't quite as efficient. 

## Writing SIMD Friendly Algorithms

SIMD algorithms require some additional care because of the rigid structure of vectorised operations. Whether we are relying on the compiler to do SIMD optimisation for us, or whether we want to write it manually, it's vitally important that we think about how to structure our calculations to fit into this SIMD framework.

### Numerical Calculations and Data Layout

Suppose we have an array of 3D vectors $V$, and we want to calculate an array $M$, where the elements of $M$ are the square magniture of each vector in $V$. 

$$M_i = \vec v_i \cdot \vec v_i = x_i^2 + y_i^2 + z_i^2$$

In principle this should parallelise extremely straight-forwardly, every element of $M$ can be calculated independently of every other. One simple data layout of $V$ is to place each vector in memory one after the other, like this:

$$[x_0, y_0, z_0, x_1, y_1, z_1, x_2, y_2, z_2, ...]$$

Let's look at what happens when we try to use SIMD to vectorise this calculation, assuming 128 bit registers and floats. 

- We load the first four values into 2 SIMD registers: these each now contain $\{x_0, y_0, z_0, x_1\}$.
- We perform a vector multiplication to obtain a register with $\{x_0^2, y_0^2, z_0^2, x_1^2\}$.
- All of these are useful intermediate values that we need for our final calculation, but their positions in registers doesn't line up well with the additions that we need to perform. $x_0$, $y_0$, and $z_0$ are all sitting in the same register but need to be added together, whilst $x_1$ should not be added to any of them and needs to be added to the next set of values. 
- Exactly how this gets solved depends on the instruction set for our architecture, but it will certainly require some data rearrangement, which wastes time and can significantly restrict the benefit that we get from using SIMD operations at all. 

Consider now a different layout of data, where instead of storing $V$ as a single array, we store it as three separate arrays:

$$X = [x_0, x_1, x_2,...]$$
$$Y = [y_0, y_1, y_2,...]$$
$$Z = [z_0, z_1, z_2,...]$$

Let's try our calculation again with this setup:

- We load our x values, y values, and z values separately, each into 2 registers. We have 2 registers with $\{x_0, x_1, x_2, x_3\}$, 2 with $\{y_0, y_1, y_2, y_3\}$, and 2 with $\{z_0, z_1, z_2, z_3\}$.
- We perform three vector multiplications to get one register with $\{x_0^2, x_1^2, x_2^2, x_3^2\}$, one with $\{y_0^2, y_1^2, y_2^2, y_3^2\}$, and one with $\{z_0^2, z_1^2, z_2^2, z_3^2\}$.
- We perform two vector additions to end up with a register containing $\{x_0^2+y_0^2+z_0^2,...\}$.
- This register now contains the first four elements of $M$, so we can now store it in RAM and begin on the next set of 4 values. 

We see with this new data layout all operations parallelise neatly without any need for shuffling data around. Data layout is a great place to start looking if you want to get more performance out of your vectorised CPU operations! 

### SIMD Optimisation and Loop Dependency

Compilers can make use of these SIMD instructions as long as the calculations are independent - we can't calculate two things in parallel if one depends on the output of the other. Determining whether things are independent in this way, especially when there are loops complicated, is not always trivial so you may not always get the most usage out of these registers. A loop like the following:

```cpp
for(int i = 0; i < 4000; i++)
{
    v[i] *= 2;
}
```

should be able to be calculated in a parallelised way, but 

```cpp
for(int i = 0; i < 4000; i++)
{
    sum += v[i];
}
```

can't because there is loop dependency. Calculating a sum like this in parallel would require reformulating the problem in a way that the compiler will not do by itself. Remember that **re-ordering floating point operations changes the result** and so many arithmetic processes cannot be automatically vectorised by the compiler, even if the vectorisation appears obvious.

Some optimisations which allow for breaking the strict rearrangement rules on floating point will allow the compiler to effectively optimise this, but as we've said previously these optimisations can be very risky for some numerical codes. Another approach is to rearrange your sum with some manual loop unrolling:

```cpp
for(int i = 0; i < 4000; i+=4)
{
    sum1 += v[i];
    sum2 += v[i+1];
    sum3 += v[i+2];
    sum4 += v[i+3];
}

sum = sum1 + sum2 + sum3 + sum4;
```

This creates four independent sum variables. When vectorised these sums can be held together in one register, and then four elements of `v` at a time are moved into another register, and vectorised additions performed. Our entire sum loop is now vectorised, and we only have to add four elements together serially at the end.

This kind of treatment does come with some architecture dependence, as you need to unroll the loop enough to fill the registers that you want to use on your target architecture (for example, a 256 bit register could hold more than 4 floats, so would need more unwinding). Templating can likewise affect the amount of unrolling needed, since we can fit more floats in a register than doubles. Note also that in this example, that we will run into problems if the number of elements does not divide by 4. The most efficient solution is usually just to pad the array out with 0s, but if that's not possible then you will need extra logic to handle the ends of the array in the general case. 

## Manual SIMD with Intrinsics

SIMD can be manually implemented using [C++ intrinsics](https://learn.microsoft.com/en-us/cpp/intrinsics/compiler-intrinsics?view=msvc-170), which map very closely onto specific assembly level instructions. These are easier to use than writing directly in assembly, and can be used to enforce that you get the exact vectorisation strategy that you want, but because of their close relationship with low-level instructions these are not as portable as normal C++ code. x86 and ARM processors have similar functionality for the most part, but a completely different set of intrinsics. In order to write portable code with this kind of approach, programmers usually detect or specify the architecture at build time and use pre-processor directives to determine which intrinsics are used, what data alignments are required, and so on.

To see how intrinsics work, consider the example of adding floats in parallel using SIMD. 
1. You load 4 (or 8) floats into a 16 (or 32) byte register from your first memory address.
2. You load 4 (or 8) floats into a 16 (or 32) byte register from your second memory address.
3. You perform a vectorised addition operation.
4. You place the resulting 4 (or 8) floats into your destination memory address.

For x86 we need the commands / includes:
```cpp
    // 128 bit definitions
    #include <xmmintrin.h>

    // 256 bit definitions
    #include <immintrin.h>

    // _mm_load_ps takes a pointer to the first float of a pack of four floats
    __m128 loaded_floats = _mm_load_ps(address);
        
    // vectorised addition, takes 2 __mm128 arguments
    __m128 result = _mm_add_ps(loaded_x, loaded_y);

    // store value into memory address, takes a pointer and an __mm128
    _mm_store_ps(address, result)

    //256 bit intrinsics
    // load a float buffer. __mm256 i
    __m256 loaded_floats = _mm256_load_ps(address);

    // performing a vector addition
    __m256 result = _mm256_add_ps(loaded_x, loaded_y)
            
    //store
    _mm256_store_ps(address, result);
```
    
for ARM we need the commands / includes:
    
```cpp
    #include <arm_neon.h>

    // Load data: takes a pointer to the first of the four floats
    // float32x4_t is for 4 floats i.e. 128 bit
    float32x4_t loaded_floats = vld1q_f32(address);
        
    // Vectorised add: takes 2 float32x4_t type arguments
    float32x4_t result = vaddq_f32(loaded_x, loaded_y);

    // store in memory: takes a pointer and a float32x4_t argument and stores the result at that address
    vst1q_f32(address, result);
```

