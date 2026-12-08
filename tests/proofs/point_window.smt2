; Z3 proof of point-window bounds, coordinate clamping, and projection uint32 safety.
; Every (check-sat) asserts the negation of an invariant and must return unsat.

(set-logic ALL)

; ---------------------------------------------------------------------------
; 1. _get_window_idx: centered and margin-offset windows stay in [0, size]
; ---------------------------------------------------------------------------
(push)
(declare-const p Real)
(declare-const roi Int)
(declare-const size Int)
(declare-const margin Int)
(declare-const p_int Int)
(declare-const left_raw Int)
(declare-const right_raw Int)

(assert (>= roi 1))
(assert (>= size roi))
(assert (>= margin 0))
; Truncated integer casts matching int(p), int(p - roi + margin), int(p + roi - margin).
(assert (<= (to_real p_int) p))
(assert (< p (to_real (+ p_int 1))))
(assert (<= (to_real left_raw) (- p (to_real (- roi margin)))))
(assert (< (- p (to_real (- roi margin))) (to_real (+ left_raw 1))))
(assert (<= (to_real right_raw) (+ p (to_real (- roi margin)))))
(assert (< (+ p (to_real (- roi margin))) (to_real (+ right_raw 1))))

(define-fun c_left () Int
  (ite (< (- p (to_real (div roi 2))) 0.0)
       0
       (ite (> (+ p (to_real (- roi (div roi 2)))) (to_real size))
            (- size roi)
            (- p_int (div roi 2)))))
(define-fun c_right () Int
  (ite (< (- p (to_real (div roi 2))) 0.0)
       roi
       (ite (> (+ p (to_real (- roi (div roi 2)))) (to_real size))
            size
            (+ (- p_int (div roi 2)) roi))))

(define-fun max_start () Int (- size roi))
(define-fun left_most () Int
  (let ((lo (ite (> left_raw 0) left_raw 0)))
    (ite (< lo max_start) lo max_start)))
(define-fun right_start () Int
  (let ((hi (- (ite (< right_raw size) right_raw size) roi)))
    (let ((lo (ite (> hi 0) hi 0)))
      (ite (< lo max_start) lo max_start))))

; Invariant: all three windows lie in [0, size] with exact width roi.
(assert (not (and
  (<= 0 c_left)
  (<= c_right size)
  (= (- c_right c_left) roi)
  (<= 0 left_most)
  (<= (+ left_most roi) size)
  (<= 0 right_start)
  (<= (+ right_start roi) size)
)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. connected_components_combine: clamped rounded coordinate bounds
; ---------------------------------------------------------------------------
(push)
(declare-const dim Int)
(declare-const raw_coord Int)
(assert (>= dim 1))

(define-fun clamped () Int
  (ite (< raw_coord 0) 0 (ite (> raw_coord (- dim 1)) (- dim 1) raw_coord)))

(assert (not (and (<= 0 clamped) (< clamped dim))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. vista_arm_projection: uint32 interior_end has no underflow for ROWS < 16
; ---------------------------------------------------------------------------
(push)
(declare-const ROWS (_ BitVec 32))
(declare-const row (_ BitVec 32))

(assert (bvuge ROWS #x00000001))
(assert (bvule ROWS #x08000000))
(assert (bvult row ROWS))

(define-fun tail () (_ BitVec 32)
  (ite (bvugt ROWS #x00000010) (bvsub ROWS #x00000010) #x00000000))
(define-fun interior_end () (_ BitVec 32)
  (bvadd #x00000010 (bvmul (bvudiv tail #x00000040) #x00000040)))

; Invariant: interior_end >= 16 always; if ROWS < 16 then interior_end == 16 and row < 16;
; if ROWS >= 16 then 16 <= interior_end <= ROWS and (interior_end - 16) % 64 == 0.
(assert (not (and
  (bvuge interior_end #x00000010)
  (=> (bvult ROWS #x00000010)
      (and (= interior_end #x00000010) (bvult row #x00000010)))
  (=> (bvuge ROWS #x00000010)
      (and (bvule interior_end ROWS)
           (= (bvurem (bvsub interior_end #x00000010) #x00000040) #x00000000)))
)))
(check-sat)
(pop)
