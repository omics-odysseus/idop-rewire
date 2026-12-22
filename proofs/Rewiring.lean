import Std

/-!
# Functional network rewiring: source release, attribution and path homology

Lean 4.24.0 · lean -j 1 proofs/Rewiring.lean

For a fixed target, each row represents a source profile on the common
expression-index interval, weighted by square roots of quadrature weights.
The declarations concern exact arithmetic under the stated hypotheses.
-/

open Lean.Grind

namespace IdopRewire

variable {R : Type}

/-! ## 1. Endpoint complementarity and the local release bound -/

/-- Positive KKT multiplier at a single-source endpoint, in exact arithmetic. -/
theorem isolated_zero [Field R] (lam c w : R)
    (hl : lam ≠ 0) (hc : c ≠ 0) (slack : lam*(c*w) = 0) :
    w = 0 := by
  have h1 := Field.inv_mul_cancel hl
  have h2 := Field.inv_mul_cancel hc
  calc
    w = c⁻¹ * (lam⁻¹ * (lam*(c*w))) := by grind
    _ = 0 := by rw [slack]; grind

theorem overlap [CommRing R] (u v : R) : (u-v)^2 + 4*u*v = (u+v)^2 := by grind

section Contrast
variable [Field R] [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R]
         [OrderedRing R] [DecidableLT R]

def release (u v : R) : R :=
  let k := (u-v)^2 - 4*u*v
  if 0 < k then k / (u+v) else 0

theorem release_bound (u v d : R) (hu : 0 ≤ u) (hv : 0 ≤ v)
    (hd : 0 ≤ d) (h : d = u-v ∨ d = v-u) :
    0 ≤ release u v ∧ release u v ≤ d := by
  unfold release
  dsimp only
  split
  · rename_i hk
    have hsum : 0 < u+v := by
      apply Classical.byContradiction
      intro h0
      have hzero : u = 0 ∧ v = 0 := by grind
      rw [hzero.1, hzero.2] at hk
      have hz : (0-0 : R)^2 - 4*0*0 = 0 := by grind
      rw [hz] at hk
      grind
    have nz : u+v ≠ 0 := by grind
    have hi := Field.inv_mul_cancel nz
    let r := ((u-v)^2 - 4*u*v)/(u+v)
    have heq : r*(u+v) = (u-v)^2 - 4*u*v := by
      dsimp [r]
      rw [Field.div_eq_mul_inv]
      grind
    have hd2 : d^2 = (u-v)^2 := by grind
    have hle : d*d ≤ d*(u+v) :=
      OrderedRing.mul_le_mul_of_nonneg_left (by grind) hd
    have huv := OrderedRing.mul_nonneg hu hv
    change 0 ≤ r ∧ r ≤ d
    constructor
    · apply Classical.byContradiction
      intro hn
      have hlt : r < 0 := by grind
      have := OrderedRing.mul_lt_mul_of_pos_right hlt hsum
      grind
    · apply Classical.byContradiction
      intro hn
      have hlt : d < r := by grind
      have := OrderedRing.mul_lt_mul_of_pos_right hlt hsum
      grind
  · grind

end Contrast

end IdopRewire

/-! ## 2. Activation geometry and conditional uniqueness -/

namespace MatchingAxioms

variable {R : Type} [CommRing R]

theorem squared_parts (u v : R) : (u-v)^2 + 4*u*v = (u+v)^2 :=
  IdopRewire.overlap u v

theorem sign_energy (p : R) :
    (2*p-1)^2 - 4*p*(1-p) = 2*(2*p-1)^2-1 := by grind

theorem unit_cost (c : R) (hc : c^2 = 2) :
    4*(1:R)*(3+2*c) = ((3+2*c)-1)^2 := by grind

theorem factor (u v t w : R) (hw : 4*w*t = (t-1)^2) :
    t*((u-v)^2 - 4*w*u*v) = (u-t*v)*(t*u-v) := by
  have h : 4*w*t*u*v = (t-1)^2*u*v := by rw [hw]
  grind

theorem root_bisector (a b c : R) (hc : c^2 = 2) (he : c*a = a+b) :
    a^2 = (3+2*c)*b^2 := by
  have ha : a = (c+1)*b := by
    have h1 : c^2*a = 2*a := by rw [hc]
    have h2 : c*(c*a) = c*(a+b) := by rw [he]
    grind
  rw [ha]
  have h : c^2*b^2 = 2*b^2 := by rw [hc]
  grind

section Ordered
variable [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R]
         [OrderedRing R]

theorem cutoff (u v t w : R) (ht : 1 < t) (hv : 0 < v)
    (hu : v ≤ u) (hw : 4*w*t = (t-1)^2) :
    0 < (u-v)^2 - 4*w*u*v ↔ t*v < u := by
  have he := factor u v t w hw
  have hu' : 0 < u := by grind
  have htu := OrderedRing.mul_lt_mul_of_pos_right ht hu'
  have ht' : 0 < t := by grind
  have hr : 0 < t*u-v := by grind
  constructor
  · intro hp
    have := OrderedRing.mul_pos ht' hp
    apply Classical.byContradiction
    intro h
    have hle : u - t*v ≤ 0 := by grind
    have := OrderedRing.mul_le_mul_of_nonneg_right hle (show 0 ≤ t*u-v by grind)
    grind
  · intro h
    have hl : 0 < u-t*v := by grind
    have := OrderedRing.mul_pos hl hr
    apply Classical.byContradiction
    intro hp
    have hle : (u-v)^2 - 4*w*u*v ≤ 0 := by grind
    have := OrderedRing.mul_le_mul_of_nonneg_left hle (show 0 ≤ t by grind)
    grind

theorem equal_cost_cutoff (u v c : R) (hc : c^2 = 2) (hpos : 1 < c)
    (hv : 0 < v) (hu : v ≤ u) :
    0 < (u-v)^2 - 4*u*v ↔ (3+2*c)*v < u := by
  have h := cutoff u v (3+2*c) 1 (by grind) hv hu (unit_cost c hc)
  grind

/-- With a >= b >= 0 the square-root coordinate scores compare as follows. -/
theorem closer_one (a b c : R) (hc : c^2 = 2) (hpos : 1 < c)
    (hb : 0 < b) (ha : b ≤ a) :
    a+b < c*a ↔ (3+2*c)*b^2 < a^2 := by
  have hca : c^2*a = 2*a := by rw [hc]
  have hcb : c^2*b^2 = 2*b^2 := by rw [hc]
  have ht := OrderedRing.mul_lt_mul_of_pos_right hpos hb
  have hp : 0 < a+(c+1)*b := by grind
  have hpc : 0 < c+1 := by grind
  have he : (c+1)*(c*a-(a+b)) = a-(c+1)*b := by grind
  have he2 : (a-(c+1)*b)*(a+(c+1)*b) = a^2-(3+2*c)*b^2 := by grind
  constructor
  · intro h
    have hm := OrderedRing.mul_pos hpc (show 0 < c*a-(a+b) by grind)
    have := OrderedRing.mul_pos (show 0 < a-(c+1)*b by grind) hp
    grind
  · intro h
    apply Classical.byContradiction
    intro hn
    have hl := OrderedRing.mul_le_mul_of_nonneg_left
        (show c*a-(a+b) ≤ 0 by grind) (show 0 ≤ c+1 by grind)
    have := OrderedRing.mul_le_mul_of_nonneg_right
        (show a-(c+1)*b ≤ 0 by grind) (show 0 ≤ a+(c+1)*b by grind)
    grind

theorem normalized_margin (f : R → R) (t : R)
    (h0 : f 0 = -1) (h1 : f 1 = 1)
    (ha : ∀ x y z : R, 0 ≤ x → x ≤ 1 → 0 ≤ y → y ≤ 1 → 0 ≤ z → z ≤ 1 →
        f (z*x+(1-z)*y) = z*f x+(1-z)*f y)
    (ht : 0 ≤ t) (ht' : t ≤ 1) : f t = 2*t-1 := by
  have h := ha 1 0 t (by grind) (by grind) (by grind) (by grind) ht ht'
  rw [h0, h1] at h
  have e : t*1+(1-t)*0 = t := by grind
  rw [e] at h
  grind

/-- The two prototypes are equally good at 2*t = 1.
    An affine response in the winning energy share, only on the active segment,
    fixes the entire positive-part rule. -/
theorem unique_release [DecidableLT R] (f : R → R) (m t : R)
    (hm : m+m = 1) (h0 : ∀ x : R, 0 ≤ x → x ≤ m → f x = 0)
    (h1 : f 1 = 1)
    (ha : ∀ z : R, 0 ≤ z → z ≤ 1 →
        f (z*1+(1-z)*m) = z*f 1+(1-z)*f m)
    (ht : 0 ≤ t) (ht' : t ≤ 1) :
    f t = if 0 < 2*t-1 then 2*t-1 else 0 := by
  split
  · rename_i hp
    have hz : 0 ≤ 2*t-1 := by grind
    have hz' : 2*t-1 ≤ 1 := by grind
    have h := ha (2*t-1) hz hz'
    have hmid := h0 m (by grind) (by grind)
    have htm : (m+m)*t = 1*t := by rw [hm]
    have he : (2*t-1)*1+(1-(2*t-1))*m = t := by grind
    rw [he,h1,hmid] at h
    grind
  · apply h0 t ht
    grind

end Ordered

end MatchingAxioms

namespace IdopRewire

variable {R : Type}

/-! ## 3. Functional partition and joint masking -/

structure Scores (R : Type) where
  strength : R
  balance : R
  shape : R
  source : R
  polarity : R

section Algebra
variable [CommRing R]

def Scores.total (c : Scores R) : R :=
  c.strength + c.balance + c.shape + c.source + c.polarity

def Scores.change (x y : Scores R) : Scores R :=
  ⟨x.strength-y.strength, x.balance-y.balance, x.shape-y.shape,
   x.source-y.source, x.polarity-y.polarity⟩

/-- S: signed overlap, I: absolute overlap, M: cross-source gain,
    C: same-source amplitude product sum, U: sorted amplitude ceiling. -/
def five (a b S I M C U : R) : Scores R :=
  ⟨(a-b)^2, 2*(a*b-(C+U)), 2*((C+U)-(I+M)), 2*M, 2*(I-S)⟩

theorem five_total (a b S I M C U : R) :
    (five a b S I M C U).total = a^2 + b^2 - 2*S := by
  unfold Scores.total five
  dsimp
  grind

theorem change_total (x y : Scores R) :
    (x.change y).total = x.total - y.total := by
  unfold Scores.total Scores.change
  dsimp
  grind

/-- A row records the two amplitudes and the signed inner product. -/
structure Row (R : Type) where
  id : Nat
  p : R
  q : R
  dot : R

def energy (rows : List (Row R)) : R :=
  (rows.map fun r => r.p^2 + r.q^2 - 2*r.dot).sum

def fits (rows : List (Row R)) (a b : R) : Prop :=
  a^2 = (rows.map fun r => r.p^2).sum ∧ b^2 = (rows.map fun r => r.q^2).sum

def score (rows : List (Row R)) (a b I M C U : R) : Scores R :=
  five a b (rows.map Row.dot).sum I M C U

theorem row_energy (rows : List (Row R)) (a b I M C U : R) (h : fits rows a b) :
    (score rows a b I M C U).total = energy rows := by
  unfold score
  rw [five_total, h.1, h.2]
  unfold energy
  clear h
  induction rows with
  | nil => simp; grind
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

theorem partition (rows : List (Row R)) (drop : Row R → Bool) :
    energy rows = energy (rows.filter drop) + energy (rows.filter fun r => !(drop r)) := by
  unfold energy
  induction rows with
  | nil => simp; grind
  | cons r rs ih =>
    cases h : drop r <;> simp [h] <;> grind

/-- Both fits are free to rematch after masking. Only their norms are fixed. -/
theorem joint_mask (rows : List (Row R)) (drop : Row R → Bool)
    (a b I M C U a' b' I' M' C' U' : R)
    (h : fits rows a b) (h' : fits (rows.filter fun r => !(drop r)) a' b') :
    ((score rows a b I M C U).change
      (score (rows.filter fun r => !(drop r)) a' b' I' M' C' U')).total =
      energy (rows.filter drop) := by
  rw [change_total, row_energy _ _ _ _ _ _ _ h, row_energy _ _ _ _ _ _ _ h']
  have eq := partition rows drop
  grind

/-- Two disjoint pieces that partition an edge set can redistribute
    individual scores, but the interaction residual sums to zero. -/
theorem zero_sum_residual (rows : List (Row R)) (part : Row R → Bool)
    (joint left right : Scores R) (h : joint.total = energy rows)
    (hl : left.total = energy (rows.filter part))
    (hr : right.total = energy (rows.filter fun r => !(part r))) :
    ((joint.change left).change right).total = 0 := by
  rw [change_total, change_total, h, hl, hr]
  have eq := partition rows part
  grind

end Algebra

/-- A joint transfer of one unit from source A to B has source term 2.
    Masking each endpoint separately and adding would count 4. -/
theorem transfer_example :
    let full := five (1 : Rat) 1 0 0 1 0 1
    let left := five (1 : Rat) 0 0 0 0 0 0
    let right := five (0 : Rat) 1 0 0 0 0 0
    let none := five (0 : Rat) 0 0 0 0 0 0
    (full.change none).source = 2 ∧
    (full.change left).source + (full.change right).source = 4 := by
  dsimp [five, Scores.change]
  grind

/-! ## 4. Nonnegativity and the quadratic release budget -/

section Bounds
variable [CommRing R] [LE R] [LT R] [Std.IsLinearOrder R]
         [Std.LawfulOrderLT R] [OrderedRing R]

def pairSum (xs : List (R × R)) : R := (xs.map fun p => p.1*p.2).sum
def budget (xs : List (R × R)) : R := (xs.map fun p => p.1^2 + p.2^2).sum

/-- The argument works for any pairing, in particular the sorted one. -/
theorem pair_bound (xs : List (R × R)) : 2*pairSum xs ≤ budget xs := by
  unfold pairSum budget
  induction xs with
  | nil => simp; grind
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    have h : 0 ≤ (x.1-x.2)^2 := OrderedRing.sq_nonneg
    grind

/-- Normalized same-source overlap c, residual pairs xs. The budget
    premise is the sum of squared release bounds for unit profiles.
    The matching premises certify the two inner-product bounds. -/
theorem five_nonnegative (a b S I M c : R) (xs : List (R × R))
    (hab : 0 ≤ a*b) (hs : S ≤ I) (hi : I ≤ a*b*c)
    (hm : 0 ≤ M) (hu : M ≤ a*b*pairSum xs)
    (hr : budget xs ≤ 2-2*c) :
    let f := five a b S I M (a*b*c) (a*b*pairSum xs)
    0 ≤ f.strength ∧ 0 ≤ f.balance ∧ 0 ≤ f.shape ∧
    0 ≤ f.source ∧ 0 ≤ f.polarity := by
  have cap : 2*pairSum xs ≤ 2-2*c := by
    have h := pair_bound xs
    grind
  have hc := OrderedRing.mul_le_mul_of_nonneg_left cap hab
  have hsquare : 0 ≤ (a-b)^2 := OrderedRing.sq_nonneg
  dsimp [five]
  grind

end Bounds

section Released
variable [Field R] [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R]
         [OrderedRing R] [DecidableLT R]

def spent (uv : List (R × R)) : R :=
  (uv.map fun p => (release p.1 p.2)^2).sum

/-- No more squared mass can be released than the normalized mismatch. -/
theorem release_budget (uv : List (R × R))
    (h : ∀ p ∈ uv, 0 ≤ p.1 ∧ 0 ≤ p.2) :
    spent uv ≤ budget uv - 2*pairSum uv := by
  unfold spent budget pairSum
  induction uv with
  | nil => simp; grind
  | cons p uv ih =>
    have hp := h p (by simp)
    have ht := ih (fun q hq => h q (by simp [hq]))
    let d := if p.1 < p.2 then p.2-p.1 else p.1-p.2
    have hd : 0 ≤ d := by unfold d; split <;> grind
    have he : d = p.1 - p.2 ∨ d = p.2 - p.1 := by unfold d; split <;> grind
    have he2 : d^2 = (p.1-p.2)^2 := by grind
    have hr := release_bound p.1 p.2 d hp.1 hp.2 hd he
    have h1 := OrderedRing.mul_le_mul_of_nonneg_left hr.2 hr.1
    have h2 := OrderedRing.mul_le_mul_of_nonneg_right hr.2 hd
    have hb : (release p.1 p.2)^2 ≤ (p.1-p.2)^2 := by
      have sq (x : R) : x^2 = x*x := by grind
      rw [← he2, sq, sq]
      exact Std.le_trans h1 h2
    simp only [List.map_cons, List.sum_cons]
    grind

theorem attributed_nonnegative (a b S I M : R) (uv lr : List (R × R))
    (h : ∀ p ∈ uv, 0 ≤ p.1 ∧ 0 ≤ p.2)
    (hn : budget uv ≤ 2) (hsplit : budget lr = spent uv)
    (hab : 0 ≤ a*b) (hs : S ≤ I) (hi : I ≤ a*b*pairSum uv)
    (hm : 0 ≤ M) (hu : M ≤ a*b*pairSum lr) :
    let f := five a b S I M (a*b*pairSum uv) (a*b*pairSum lr)
    0 ≤ f.strength ∧ 0 ≤ f.balance ∧ 0 ≤ f.shape ∧
    0 ≤ f.source ∧ 0 ≤ f.polarity := by
  have hr := release_budget uv h
  exact five_nonnegative a b S I M _ lr hab hs hi hm hu (by grind)

end Released

/-! ## 5. Cycle–boundary intersection in a nested filtration -/

/-- Z_q(s) ∩ B_q(t) = A_q(s) ∩ ∂A_(q+1)(t), for s ≤ t.
    Early/Late are allowed q-chains, Next are allowed (q+1)-chains at t. -/
theorem regular_intersection {C D E : Type} [Zero E]
    (Early Late : C → Prop) (Next : D → Prop)
    (boundary : D → C) (lower : C → E)
    (nested : ∀ x, Early x → Late x) (squareZero : ∀ y, lower (boundary y) = 0)
    (z : C) :
    ((Early z ∧ lower z = 0) ∧
       ∃ y, (Next y ∧ Late (boundary y)) ∧ boundary y = z) ↔
    (Early z ∧ ∃ y, Next y ∧ boundary y = z) := by
  constructor
  · rintro ⟨⟨hz,_⟩,y,⟨hy,_⟩,eq⟩
    exact ⟨hz,y,hy,eq⟩
  · rintro ⟨hz,y,hy,rfl⟩
    exact ⟨⟨hz,squareZero y⟩,y,⟨hy,nested _ hz⟩,rfl⟩

end IdopRewire
