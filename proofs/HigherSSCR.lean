import Std

/-!
# Higher-order shared support and certified reuse

A deletion preserves an ambient class when at least one representative avoids
the deleted set. Representatives of the same class may differ between faces.
Over F₂ the cardinality of a finite subspace of dimension d is 2^d. We make
this input explicit so that only Lean's standard library is needed.
-/

namespace IdopRewire.Higher

variable {G H C : Type}

section Deletion

variable (rep : H → C → Prop) (touch : C → G → Prop)

def survives (A : G → Prop) (h : H) : Prop :=
  ∃ c, rep h c ∧ ∀ v, A v → ¬ touch c v

def face (T : G → Prop) (i : G) : G → Prop := fun v => T v ∧ v ≠ i

def common (T : G → Prop) (h : H) : Prop :=
  ∀ i, T i → survives rep touch (face T i) h

def proper (A T : G → Prop) : Prop :=
  (∀ v, A v → T v) ∧ ∃ i, T i ∧ ¬ A i

theorem antitone {A B : G → Prop} (sub : ∀ v, A v → B v) {h : H} :
    survives rep touch B h → survives rep touch A h := by
  rintro ⟨c, hc, avoid⟩
  exact ⟨c, hc, fun v hv => avoid v (sub v hv)⟩

theorem whole_to_faces (T : G → Prop) (h : H) :
    survives rep touch T h → common rep touch T h := by
  intro full i _
  exact antitone rep touch (fun _ hv => hv.1) full

/-- Codimension-one deletions suffice, for a team of arbitrary size. -/
theorem faces_iff_proper (T : G → Prop) (h : H) :
    common rep touch T h ↔ ∀ A, proper A T → survives rep touch A h := by
  constructor
  · rintro all A ⟨sub, i, hi, notIn⟩
    apply antitone rep touch (B := face T i) _ (all i hi)
    intro v hv
    exact ⟨sub v hv, fun eq => notIn (eq ▸ hv)⟩
  · intro all i hi
    exact all (face T i) ⟨fun _ hv => hv.1, i, hi, fun hv => hv.2 rfl⟩

end Deletion

section Dimension

open Classical

noncomputable def size (P : H → Prop) : List H → Nat
  | [] => 0
  | h :: xs => size P xs + if P h then 1 else 0

/-- A count certificate for an F₂ dimension on a complete list of ambient classes. -/
def rankCert (xs : List H) (P : H → Prop) (d : Nat) : Prop :=
  size P xs = 2 ^ d

private theorem count_inclusion (P Q : H → Prop) (sub : ∀ h, P h → Q h)
    (xs : List H) :
    size P xs ≤ size Q xs ∧
    (size P xs = size Q xs → ∀ h ∈ xs, Q h → P h) := by
  induction xs with
  | nil => simp [size]
  | cons x xs ih =>
    have step : (if P x then 1 else 0 : Nat) ≤ (if Q x then 1 else 0) := by
      by_cases hp : P x
      · simp [hp, sub x hp]
      · simp [hp]
    simp only [size]
    constructor
    · exact Nat.add_le_add ih.1 step
    intro eq h hh hq
    rcases List.mem_cons.mp hh with rfl | tail
    · apply Classical.byContradiction; intro hp
      simp [hp, hq] at eq
      omega
    · exact ih.2 (by omega) h tail hq

theorem rank_inclusion {xs : List H} (all : ∀ h, h ∈ xs) {P Q : H → Prop}
    {a b : Nat} (p : rankCert xs P a) (q : rankCert xs Q b)
    (sub : ∀ h, P h → Q h) :
    a ≤ b ∧ (a = b ↔ ∀ h, Q h → P h) := by
  have count := count_inclusion P Q sub xs
  unfold rankCert at p q
  have mono : a ≤ b :=
    (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (p ▸ q ▸ count.1)
  refine ⟨mono, ?_, ?_⟩
  · intro eq h
    exact count.2 (by rw [p, q, eq]) h (all h)
  · intro back
    apply Nat.le_antisymm mono
    apply (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    rw [← q, ← p]
    exact (count_inclusion Q P back xs).1

/-- For nested spaces A ⊆ B ⊆ H, the defect detects a witness in B \ A. -/
theorem positive_iff {xs : List H} (all : ∀ h, h ∈ xs) {A B : H → Prop}
    {a b : Nat} (ra : rankCert xs A a) (rb : rankCert xs B b)
    (sub : ∀ h, A h → B h) :
    0 < b - a ↔ ∃ h, B h ∧ ¬ A h := by
  obtain ⟨le, iff⟩ := rank_inclusion all ra rb sub
  constructor
  · intro pos
    apply Classical.byContradiction; intro none
    have eq : a = b := iff.mpr fun h hb => by
      apply Classical.byContradiction; intro ha
      exact none ⟨h, hb, ha⟩
    omega
  · rintro ⟨h, hb, ha⟩
    have ne : a ≠ b := fun eq => ha (iff.mp eq h hb)
    omega

/-- For q = b-a and loss = d-a, q=loss>0 characterizes strict joint support. -/
theorem strict_iff (rep : H → C → Prop) (touch : C → G → Prop) (T : G → Prop)
    {xs : List H} (all : ∀ h, h ∈ xs) {a b d : Nat}
    (ra : rankCert xs (survives rep touch T) a)
    (rb : rankCert xs (common rep touch T) b)
    (rd : rankCert xs (fun _ => True) d) :
    (b-a = d-a ∧ 0 < b-a) ↔
    (∀ A, proper A T → ∀ h, survives rep touch A h) ∧
    (∃ h, ¬ survives rep touch T h) := by
  have le := (rank_inclusion all ra rb (whole_to_faces rep touch T)).1
  obtain ⟨bd, full⟩ := rank_inclusion all rb rd (fun _ _ => trivial)
  have pos := positive_iff all ra rd (fun _ _ => trivial)
  constructor
  · rintro ⟨eq, nonzero⟩
    have hi := full.mp (by omega)
    obtain ⟨h, _, miss⟩ := pos.mp (by omega)
    exact ⟨fun A sub h => (faces_iff_proper rep touch T h).mp (hi h trivial) A sub,
           h, miss⟩
  · rintro ⟨faces, h, miss⟩
    have eq := full.mpr (fun x _ => (faces_iff_proper rep touch T x).mpr
      (fun A sub => faces A sub x))
    have loss := pos.mpr ⟨h, trivial, miss⟩
    omega


/-- Restricting the intersection to two faces gives the conditional pair bound. -/
theorem conditional_bounds (rep : H → C → Prop) (touch : C → G → Prop)
    (T : G → Prop) {i j : G} (hi : T i) (hj : T j)
    {xs : List H} (all : ∀ h, h ∈ xs) {a b c d : Nat}
    (ra : rankCert xs (survives rep touch T) a)
    (rb : rankCert xs (common rep touch T) b)
    (rc : rankCert xs (fun h => survives rep touch (face T i) h ∧
                                survives rep touch (face T j) h) c)
    (rd : rankCert xs (fun _ => True) d) :
    a ≤ b ∧ b-a ≤ c-a ∧ c-a ≤ d-a := by
  have ab := (rank_inclusion all ra rb (whole_to_faces rep touch T)).1
  have bc := (rank_inclusion all rb rc (fun _ hx => ⟨hx i hi, hx j hj⟩)).1
  have cd := (rank_inclusion all rc rd (fun _ _ => trivial)).1
  omega

end Dimension

section Projection

variable {V A : Type} [Zero V] [Add V]

/-- Additive closure: the F₂ span when V is a binary vector space. -/
inductive Span (rows : V → Prop) : V → Prop
  | zero : Span rows 0
  | row {v} : rows v → Span rows v
  | add {u v} : Span rows u → Span rows v → Span rows (u + v)

/-- A generator with zero projection needs no surviving witness. -/
theorem cover {D E : V → Prop} (cert : ∀ v, D v → v = 0 ∨ Span E v) :
    ∀ v, Span D v → Span E v := by
  intro v hv
  induction hv with
  | zero => exact Span.zero
  | row h =>
    rcases cert _ h with rfl | ok
    · exact Span.zero
    · exact ok
  | add _ _ x y => exact Span.add x y

theorem mutual_cover {D E : V → Prop}
    (de : ∀ v, D v → v = 0 ∨ Span E v)
    (ed : ∀ v, E v → v = 0 ∨ Span D v) :
    Span D = Span E :=
  funext fun x => propext ⟨cover de x, cover ed x⟩

/-- Active exterior arcs are grouped by weak connectivity after deleting T. -/
def blocks (terminal : A → Prop) (link : A → A → Prop) (a b : A) : Prop :=
  terminal a ∧ terminal b ∧ link a b

/-- Both graphs use the same incident arc coordinates. The full projected cycle
space is specified by vertex parity and one parity test per exterior block.
A face is generated by projected boundaries and pairs from one restored star. -/
def scores (T : G → Prop) (star : G → A → Prop) (terminal : A → Prop)
    (bit : A → V) (markedEven : V → Prop) (blockEven : (A → Prop) → V → Prop)
    (rank : (V → Prop) → Nat) (B : V → Prop) (R : A → A → Prop) : Nat × Nat :=
  let Z := fun x => markedEven x ∧ ∀ a, terminal a → blockEven (R a) x
  let W := fun i => Span fun x => B x ∨ ∃ a b,
    star i a ∧ star i b ∧ R a b ∧ x = bit a + bit b
  (rank (fun x => ∀ i, T i → W i x) - rank B, rank Z - rank B)

/-- Only terminal-to-terminal connectivity is needed. No condition is imposed
on other exterior vertices, or on the equality of the two generator lists. -/
theorem certified_reuse (T : G → Prop) (star : G → A → Prop) (terminal : A → Prop)
    (bit : A → V) (markedEven : V → Prop) (blockEven : (A → Prop) → V → Prop)
    (rank : (V → Prop) → Nat) (D E : V → Prop) (old new : A → A → Prop)
    (de : ∀ v, D v → v = 0 ∨ Span E v)
    (ed : ∀ v, E v → v = 0 ∨ Span D v)
    (links : ∀ a b, terminal a → terminal b → (old a b ↔ new a b)) :
    scores T star terminal bit markedEven blockEven rank (Span D) (blocks terminal old) =
    scores T star terminal bit markedEven blockEven rank (Span E) (blocks terminal new) := by
  have same : blocks terminal old = blocks terminal new := by
    funext a b
    apply propext
    constructor
    · rintro ⟨ha,hb,h⟩
      exact ⟨ha,hb,(links a b ha hb).mp h⟩
    · rintro ⟨ha,hb,h⟩
      exact ⟨ha,hb,(links a b ha hb).mpr h⟩
  rw [mutual_cover de ed, same]

end Projection

end IdopRewire.Higher
