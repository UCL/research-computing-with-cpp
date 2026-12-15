---
title: Preliminary Mathematics
---

# Background: Preliminary Mathematics

A certain amount of mathematics is necessary to be able to write and reason about programs, or to describe computational problems precisely. As a scientific computing course, we will be looking at examples from a range of scientific disciplines which will use some amount of mathematics as a common language. So, while this course is intended for a wide audience and no problem will require specific domain knowledge from a particular science, we do require that you understand the meaning of some common mathematical notations and the basics of what they are describing. **This is especially important for the assessments as we will draw upon this language and notation when describing problems.**

## Algebra and arithmetic

We expect you to be able to understand equations in elementary algebra including polynomials, exponentials, and logarithms, and to solve straight-forward equations involving these terms. See e.g. the notes on complexity in week 7 for an idea of the kind of use of elementary algebra in the course. 

You should understand:

- The meaning of _associative_ and _commutative_ operations.
- Sum notation $\sum_{i = 0}^{N} x_i = x_0 + x_1 + ... + x_N$.
- Product notation $\prod_{i=0}^{N} x_i = x_0 \times x_1 \times ... \times x_N$. 
- Modular arithmetic, and the notation $n (\text{mod}\,m)$ for $n$ modulo $m$. 

## Sets and Functions

You should understand:

- What a set is, and notation for defining sets and set membership (e.g. $x \in A$). 
- What a function is, and the function notation $f: A \rightarrow B$ (a function called $f$ that maps elements of set $A$ to elements of set $B$).
- What function composition is, and the following notation that if $f: A \rightarrow B$ and $g: B \rightarrow C$, then $g \circ f: A \rightarrow C$ is a function where $(g \circ f)(x) = g(f(x))$. 
- What a one-to-one function (a.k.a a bijection) is, and the notation $f^{-1}$ for the inverse.
- Notation for numerical intervals:
  - $[a, b]$ denotes the "closed interval", the range $a \le x \le b$ (includes the end points);
  - $(a, b)$ denotes the "open interval", the range $a \lt x \lt b$ (excludes end points);
  - $[a, b)$ denotes the "half-open interval", the range $a \le x \lt b$ (excludes one end point). 
- Notation for, and meaning of, the following common sets:
  - $\mathbb{N}$, the natural numbers;
  - $\mathbb{Z}$, the integers;
  - $\mathbb{R}$, the real numbers;
  - $\mathbb{B}$, the booleans $\mathbb{B} = \{\text{True}, \text{False}\}$.
- Notation for the powerset of a set, $\mathcal{P}(A)$, the set of all subsets of the set $A$. This is useful for understanding functions that return collections of objects. For example, a function that takes an integer $n$ and returns all the elements of $A$ that are divisible by $n$ would be a function $f: \mathbb{N} \rightarrow \mathcal{P}(A)$ from the natural numbers to the powerset of $A$.

You are not expected to have any further background in set theory or be able to write set theoretic proofs. 

## Logic

You should understand:

- Boolean (true/false) values and variables.
- Notation for propositional logic/boolean formulae ($A \land B$, $A \lor B$, $A \implies B$, $A \iff B$,  $\lnot A$).
- Quantifiers ($\exists$ meaning "there exists", $\forall$ meaning "for all"). 
- Notations for predicates $P(x)$.

For example you should be able to understand $\forall x \in A . P(x) \implies Q(x)$ to mean "for any element $x$ in the set $A$, if $P(x)$ is true then $Q(x)$ is true", and $\exists y \in B . R(y)$ to mean "there exists an element $y$ in the set $B$ such that the formula $R(y)$ is true".

## Calculus

You should understand:

- The basic idea of integration and its notation $\int_a^b f(x) dx$. 
  - You do not need to be able to _do_ integration yourself, but you should be familiar with what it means and be able to understand a simple numerical integration method like the [trapezium rule](https://en.wikipedia.org/wiki/Trapezoidal_rule). 
- The basic idea of differentiation and its notation $\frac{df}{dx}$. 
  - You do not need to be able to do the differentiation itself but you should understand its meaning well enough to understand the basic numerical approximation $\frac{df}{dx} \approx \frac{f(x + \Delta x) - f(x - \Delta x)}{2 \Delta x}$. 

## Probability and Statistics

You should understand:

- The idea of a probability value, and that probability lies between $0$ and $1$ inclusive. 
- The meaning of, and how to calculate, the following:
  - mean,
  - median,
  - mode,
  - variance,
  - standard deviation.

## Geometry, Vectors, and Matrices

You should understand:

- The concepts of a vector, a matrix, a vector space, and their dimensions.
- How to calculate the magnitude of a vector. 
- The concept of a unit vector $\hat v$ and how to calculate it.
- Vector addition / subtraction.
- Vector dot product $v \cdot w$ and how to calculate it.
- Matrix addition / subtraction.
- Matrix-matrix product $M N$ and how to calculate it. 
- Matrix-vector product $M v$ and how to calculate it. 
- Compatibility of matrices/vectors for different operations based on their dimensions (e.g. vector dot product requires both vectors to be the same length). 
- Vector notation $v_i$ or $v[i]$ for an element of a vector. 
- Matrix notation $M_{ij}$ for an element of a matrix. 

## Graphs 

Graphs may be unfamiliar to those of you without a significant computing background, so we will give a brief explanation here as they are crucial in many computer science problems. 

A graph is a set of vertices (sometimes called nodes), $V$, and a set (or multi-set) of edges, $E$. Each element of $E$ is a pair of vertices $(v_i, v_j)$ denoting that $v_i$ is connected to $v_j$ by an edge. Graphs can be used to represent a very wide range of data where the relationships between objects are important, for example representing railway stations as vertices and the connections between them as edges. Graphs are represented visually by drawing vertices as points or circles and edges as lines connecting them. Edges may be _undirected_, allowing movement in either direction, or _directed_, with an arrow indicating the permitted direction. A _path_ follows a (non-empty) sequence of edges from one vertex to another, respecting their directions in a directed graph. A _cycle_ follows edges back to its starting vertex without repeating other vertices.

There are a number of kinds of graphs that are important to know about.

- Simple graphs: these are undirected graphs where there is at most one edge connecting any two vertices, and no edge connects a vertex to itself.
- Multigraphs: these are graphs where there may be more than one edge connecting a given pair of vertices. We will specify when such we are referring to a multi-graph, but you should be aware that some sources will use the term "graph" to refer to multigraphs, so be sure to pay attention to context. 
- Labeled graphs: these are graphs where vertices, edges, or both, also have a label carrying additional information. Common applications of labels are to categorise vertices/edges by labelling them with properties, or to carry numerical data such as in a _flow network_ where edges are labelled by their capacity. 
- Directed graphs: these are graphs where the edges have a direction and so the ordering of the pair is important. An edge $(v_i, v_j)$ permits movement along a path from $v_i$ to $v_j$ but _not_ in the other direction. A connecting edge in the opposite direction, $(v_j, v_i)$, is considered a separate edge. 
- Directed acyclic graphs: these are directed graphs where there is no path of non-zero length, following the directions of the edges, from a vertex back to itself. 
- Trees: these are (in general) connected, acyclic, undirected graphs. In computer science we will almost exclusively deal with trees with a given _root_, which imposes a hierarchical relation over the vertices in the graph. Every node has at most one _parent_ (only the root has no parent), but have multiple _children_. A vertex with no children is called a "leaf", and a vertex with multiple children is sometimes called a "branch". Vertices are usually labelled with some kind of data. **These are arguably the most widely used graph structure in computing and are essential for many algorithms and data structures.**
- Binary trees: these are trees where each vertex has at most two children (usually called the left and right child). A common definition is that a vertex either has _no_ children (a leaf) or it has exactly two (a branch). An extremely important special case is the _binary search tree_ (BST), where data is ordered so that for any vertex labelled with data $d$, all the vertices in the left sub-tree have data $d^\prime < d$ and all the vertices in the right sub-tree have data $d^\prime > d$. 
- Linked lists: these are directed graphs where vertices are labelled with data and each vertex has at most one successor (but may have multiple predecessors). These are a common data structure for many algorithms processing lists of data but are less commonly used in languages like C++ due to the performance benefits of random access arrays (see the data structures notes for more information). 

You will not need to know any graph algorithms or results of graph theory by heart, but you should understand what a graph is, what vertices and edges are, and what a path from one vertex to another is. You should also be able to recognise the kinds of graphs described above. You can find information about how we represent graphs in the notes on data structures. 