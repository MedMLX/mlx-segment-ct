; Z3 proof of streaming ring buffer slice invariants and sliding-window coverage.
; Every (check-sat) asserts the negation of an invariant and must return unsat.

(set-logic ALL)

; ---------------------------------------------------------------------------
; 1. ring_slices(origin, length, depth): valid, disjoint, exact partition
; ---------------------------------------------------------------------------
(push)
(declare-const origin Int)
(declare-const length Int)
(declare-const depth Int)

(assert (>= origin 0))
(assert (>= length 1))
(assert (<= length depth))

(define-fun slot () Int (mod origin depth))
(define-fun first_len () Int (ite (< length (- depth slot)) length (- depth slot)))
(define-fun second_len () Int (- length first_len))

; Part 1: source [0, first_len) -> dst [slot, slot + first_len)
; Part 2 (when first_len < length): source [first_len, length) -> dst [0, second_len)
(assert (not (and
  (<= 0 slot)
  (< slot depth)
  (<= 1 first_len)
  (<= (+ slot first_len) depth)
  (= (+ first_len second_len) length)
  (=> (< first_len length)
      (and (> second_len 0)
           (<= second_len slot)))
)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. window_starts(size, patch, overlap): full [0, size) coverage, no OOB
; ---------------------------------------------------------------------------
(push)
(declare-const size Int)
(declare-const patch Int)
(declare-const step Int)
(declare-const i Int)
(declare-const v Int)

(assert (>= patch 1))
(assert (>= size patch))
(assert (>= step 1))
(assert (<= step patch))

(define-fun count () Int (+ (div (+ (- size patch) (- step 1)) step) 1))
(define-fun start_of ((k Int)) Int (ite (< (* k step) (- size patch)) (* k step) (- size patch)))

(assert (<= 0 i))
(assert (< i count))
(assert (<= 0 v))
(assert (< v size))

; Witness index k = min(v / step, count - 1) covers voxel v.
(define-fun k_cov () Int (ite (< (div v step) (- count 1)) (div v step) (- count 1)))

(assert (not (and
  (>= count 1)
  (= (start_of 0) 0)
  (= (+ (start_of (- count 1)) patch) size)
  (<= 0 (start_of i))
  (<= (+ (start_of i) patch) size)
  (<= (start_of k_cov) v)
  (< v (+ (start_of k_cov) patch))
)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. Ring-slot clearance safety before reuse at plane + depth
; ---------------------------------------------------------------------------
(push)
(declare-const padded0 Int)
(declare-const depth Int)
(declare-const lo Int)
(declare-const hi Int)
(declare-const p Int)

(assert (>= depth 1))
(assert (>= padded0 depth))
(assert (<= 0 lo))
(assert (< lo hi))
(assert (<= hi padded0))
(assert (<= (- hi lo) depth))

(define-fun clear_len () Int
  (ite (< (- hi lo) (- (- padded0 depth) lo))
       (- hi lo)
       (- (- padded0 depth) lo)))

(assert (<= lo p))
(assert (< p hi))

; Invariant: plane p needs slot clearing iff p + depth < padded0.
(assert (not (ite (< (+ p depth) padded0)
                  (and (> clear_len 0) (< p (+ lo clear_len)))
                  (>= p (+ lo clear_len)))))
(check-sat)
(pop)
