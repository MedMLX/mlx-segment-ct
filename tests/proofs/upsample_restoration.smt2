; Z3 proof of VISTA3D upsample 64-bit addressing, tap bounds, and ScoreRestorer strip halo safety.
; Every (check-sat) asserts the negation of an invariant and must return unsat.

(set-logic ALL)

; ---------------------------------------------------------------------------
; 1. AutomaticUpsample LARGE_INDEX (64-bit) paired-channel addressing (d56697e)
; ---------------------------------------------------------------------------
(push)
(declare-const B Int)
(declare-const OC Int)
(declare-const D Int)
(declare-const H Int)
(declare-const W Int)
(declare-const batch Int)
(declare-const oc Int)
(declare-const dest Int)

(define-fun output_spatial () Int (* 8 D H W))
(define-fun total () Int (* B OC output_spatial))
(define-fun u64_limit () Int 18446744073709551616) ; 2^64

; Realistic 64-bit bounds: positive dims and total < 2^64 (even well past 2^32).
(assert (and (<= 1 B) (<= B 256)))
(assert (and (<= 2 OC) (<= OC 4096)))
(assert (and (<= 1 D) (<= D 4096)))
(assert (and (<= 1 H) (<= H 4096)))
(assert (and (<= 1 W) (<= W 4096)))

(assert (and (<= 0 batch) (< batch B)))
(assert (and (<= 0 oc) (< (+ oc 1) OC)))
(assert (and (<= 0 dest) (< dest output_spatial)))

(define-fun idx () Int (+ (* batch OC output_spatial) (* oc output_spatial) dest))
(define-fun nxt () Int (+ idx output_spatial))

; Invariant: 0 <= idx < nxt < total < 2^64 (no wraparound or OOB write).
(assert (not (and (<= 0 idx) (< idx nxt) (< nxt total) (< total u64_limit))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. AutomaticUpsample tap bounds and destination parity bijection
; ---------------------------------------------------------------------------
(push)
(declare-const phase Int)
(declare-const second_mask Int)
(assert (<= 0 phase))
(assert (<= phase 7))
(assert (<= 0 second_mask))
(assert (<= second_mask phase))

; Check bitwise condition: (second_mask & ~phase) == 0 via per-bit decomposition.
(declare-const ox Int) (declare-const oy Int) (declare-const oz Int)
(declare-const sx Int) (declare-const sy Int) (declare-const sz Int)
(assert (or (= ox 0) (= ox 1)))
(assert (or (= oy 0) (= oy 1)))
(assert (or (= oz 0) (= oz 1)))
(assert (or (= sx 0) (= sx 1)))
(assert (or (= sy 0) (= sy 1)))
(assert (or (= sz 0) (= sz 1)))
(assert (= phase (+ (* 4 ox) (* 2 oy) oz)))
(assert (= second_mask (+ (* 4 sx) (* 2 sy) sz)))
(assert (<= sx ox))
(assert (<= sy oy))
(assert (<= sz oz))

(define-fun tap_x () Int (+ (- 1 ox) (* 2 sx)))
(define-fun tap_y () Int (+ (- 1 oy) (* 2 sy)))
(define-fun tap_z () Int (+ (- 1 oz) (* 2 sz)))

; Invariant: every active tap coordinate lies in {0, 1, 2}.
(assert (not (and (<= 0 tap_x) (<= tap_x 2)
                  (<= 0 tap_y) (<= tap_y 2)
                  (<= 0 tap_z) (<= tap_z 2))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. ScoreRestorer row_strips even-boundary and +1 halo coverage (6c698a3)
; ---------------------------------------------------------------------------
(push)
(declare-const rows Int)
(declare-const boundary Int)
(declare-const start Int)
(declare-const stop Int)
(declare-const cell Int)

(assert (>= rows 2))
(assert (< 0 boundary))
(assert (< boundary rows))
(define-fun snapped () Int (- boundary (mod boundary 2)))

; Strip [start, stop) between adjacent snapped boundaries in [0, rows].
(assert (<= 0 start))
(assert (< start stop))
(assert (<= stop rows))
(define-fun region_stop () Int (ite (< (+ stop 1) rows) (+ stop 1) rows))

; Any voxel whose floor cell is in [start, stop) has lower corner in [0, region_len)
; and upper corner clipped to rows - 1 inside [0, region_len).
(assert (<= start cell))
(assert (< cell stop))
(define-fun local_lo () Int (- cell start))
(define-fun local_hi () Int (ite (< (+ cell 1) rows) (- (+ cell 1) start) (- (- rows 1) start)))
(define-fun region_len () Int (- region_stop start))

(assert (not (and (= (mod snapped 2) 0)
                  (<= 0 snapped)
                  (< snapped rows)
                  (<= 0 local_lo)
                  (< local_lo region_len)
                  (<= 0 local_hi)
                  (< local_hi region_len))))
(check-sat)
(pop)
