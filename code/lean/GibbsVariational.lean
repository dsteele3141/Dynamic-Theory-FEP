/-
  DTG — the Gibbs variational principle (Project 2 / Paper A; doc 29; roadmap P8, bridge B1).

  Finite state space ι, energies E, temperature T > 0, distribution p (pᵢ ≥ 0, Σ pᵢ = 1):
      F[p] = Σ pᵢ Eᵢ + T Σ pᵢ ln pᵢ ≥ −T ln Z,   Z = Σ exp(−Eᵢ/T),
  with equality IF AND ONLY IF p is the Boltzmann–Gibbs distribution qᵢ = exp(−Eᵢ/T)/Z.

  Route: the exact decomposition F[p] = −T ln Z + T · KL(p ‖ q)   (doc 08's
  F_neq = F_eq + kT·KL, now formal), plus Gibbs' inequality KL ≥ 0 via ln x ≤ x − 1.
  This is the SI postscript's central identity (A = kT·F rests on it), proved rather than
  imported. Convention: Real.log 0 = 0 in Mathlib, so 0 · ln 0 = 0 automatically.

  Compile (does not modify the Dynamic-Theory repo):
    cd ~/lean/Dynamic-Theory && lake env lean <path>/GibbsVariational.lean
-/
import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace DTG.GibbsVariational

open Finset

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Partition function. -/
noncomputable def Z (E : ι → ℝ) (T : ℝ) : ℝ := ∑ i, Real.exp (-E i / T)

/-- Boltzmann–Gibbs distribution. -/
noncomputable def gibbs (E : ι → ℝ) (T : ℝ) (i : ι) : ℝ := Real.exp (-E i / T) / Z E T

/-- Free-energy functional F[p] = ⟨E⟩_p − T·S[p], with S[p] = −Σ p ln p. -/
noncomputable def freeEnergy (E : ι → ℝ) (T : ℝ) (p : ι → ℝ) : ℝ :=
  ∑ i, p i * E i + T * ∑ i, p i * Real.log (p i)

/-- Relative entropy KL(p ‖ q) = Σ (p ln p − p ln q). -/
noncomputable def KL (p q : ι → ℝ) : ℝ := ∑ i, (p i * Real.log (p i) - p i * Real.log (q i))

variable (E : ι → ℝ) (T : ℝ)

theorem Z_pos : 0 < Z E T :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

theorem gibbs_pos (i : ι) : 0 < gibbs E T i := div_pos (Real.exp_pos _) (Z_pos E T)

theorem gibbs_sum : ∑ i, gibbs E T i = 1 := by
  unfold gibbs
  rw [← Finset.sum_div]
  exact div_self (Z_pos E T).ne'

theorem log_gibbs (i : ι) : Real.log (gibbs E T i) = -E i / T - Real.log (Z E T) := by
  unfold gibbs
  rw [Real.log_div (Real.exp_pos _).ne' (Z_pos E T).ne', Real.log_exp]

/-- **Exact decomposition** (doc 08): F[p] = −T ln Z + T · KL(p ‖ Boltzmann), for any
    normalised p and any T ≠ 0. -/
theorem free_energy_decomposition (hT : T ≠ 0) (p : ι → ℝ) (hp : ∑ i, p i = 1) :
    freeEnergy E T p = -T * Real.log (Z E T) + T * KL p (gibbs E T) := by
  have key : ∑ i, p i * Real.log (gibbs E T i) = -(∑ i, p i * E i) / T - Real.log (Z E T) := by
    have h1 : ∀ i, p i * Real.log (gibbs E T i) = -(p i * E i) / T - p i * Real.log (Z E T) := by
      intro i; rw [log_gibbs]; ring
    rw [Finset.sum_congr rfl (fun i _ => h1 i), Finset.sum_sub_distrib, ← Finset.sum_mul, hp,
        ← Finset.sum_div, Finset.sum_neg_distrib]
    ring
  unfold freeEnergy KL
  rw [Finset.sum_sub_distrib, key]
  field_simp
  ring

/-- One term of Gibbs' inequality: p ln p − p ln q ≥ p − q for p ≥ 0, q > 0. -/
theorem term_bound (p q : ℝ) (hp : 0 ≤ p) (hq : 0 < q) :
    p - q ≤ p * Real.log p - p * Real.log q := by
  rcases hp.eq_or_lt with h | h
  · subst h; simp; linarith
  · have hl := Real.log_le_sub_one_of_pos (div_pos hq h)
    rw [Real.log_div hq.ne' h.ne'] at hl
    have hm := mul_le_mul_of_nonneg_left hl h.le
    have : p * (q / p - 1) = q - p := by field_simp
    nlinarith [hm, this]

omit [Nonempty ι] in
/-- **Gibbs' inequality**: KL(p ‖ q) ≥ 0 for distributions p ≥ 0 and q > 0. -/
theorem KL_nonneg (p q : ι → ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1)
    (hq0 : ∀ i, 0 < q i) (hq : ∑ i, q i = 1) : 0 ≤ KL p q := by
  unfold KL
  have h := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset ι)) =>
    term_bound (p i) (q i) (hp0 i) (hq0 i))
  rw [Finset.sum_sub_distrib, hp, hq] at h
  linarith

/-- **Gibbs variational principle**: F[p] ≥ −T ln Z for every distribution p (T > 0). -/
theorem gibbs_variational (hT : 0 < T) (p : ι → ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) :
    -T * Real.log (Z E T) ≤ freeEnergy E T p := by
  rw [free_energy_decomposition E T hT.ne' p hp]
  have := KL_nonneg p (gibbs E T) hp0 hp (gibbs_pos E T) (gibbs_sum E T)
  nlinarith [mul_nonneg hT.le this]

/-- The bound is attained by the Boltzmann–Gibbs distribution. -/
theorem gibbs_attains (hT : T ≠ 0) : freeEnergy E T (gibbs E T) = -T * Real.log (Z E T) := by
  rw [free_energy_decomposition E T hT _ (gibbs_sum E T)]
  unfold KL
  simp

/-- **Equality case**: F[p] = −T ln Z IF AND ONLY IF p is Boltzmann–Gibbs. -/
theorem gibbs_variational_eq_iff (hT : 0 < T) (p : ι → ℝ) (hp0 : ∀ i, 0 ≤ p i)
    (hp : ∑ i, p i = 1) :
    freeEnergy E T p = -T * Real.log (Z E T) ↔ p = gibbs E T := by
  constructor
  · intro hF
    rw [free_energy_decomposition E T hT.ne' p hp] at hF
    have hKL : KL p (gibbs E T) = 0 := by
      have : T * KL p (gibbs E T) = 0 := by linarith
      exact (mul_eq_zero.mp this).resolve_left hT.ne'
    set q := gibbs E T with hqdef
    have hq0 := gibbs_pos E T
    have hq := gibbs_sum E T
    -- each slack term (p ln p − p ln q) − (p − q) is ≥ 0 and they sum to 0
    have hs : ∑ i, ((p i * Real.log (p i) - p i * Real.log (q i)) - (p i - q i)) = 0 := by
      rw [Finset.sum_sub_distrib]
      unfold KL at hKL
      rw [hKL, Finset.sum_sub_distrib, hp, hq]; ring
    have hz := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => by
      linarith [term_bound (p i) (q i) (hp0 i) (hq0 i)])).mp hs
    funext i
    have hi := hz i (Finset.mem_univ i)
    rcases (hp0 i).eq_or_lt with h0 | hpos
    · -- p i = 0 forces q i = 0, contradicting q i > 0
      rw [← h0] at hi; simp at hi; linarith [hq0 i]
    · by_contra hne
      have hratio : q i / p i ≠ 1 := by
        intro h1; apply hne; field_simp at h1; linarith
      have hlt := Real.log_lt_sub_one_of_pos (div_pos (hq0 i) hpos) hratio
      rw [Real.log_div (hq0 i).ne' hpos.ne'] at hlt
      have hm := mul_lt_mul_of_pos_left hlt hpos
      have : p i * (q i / p i - 1) = q i - p i := by field_simp
      nlinarith [hm, this, hi]
  · rintro rfl
    exact gibbs_attains E T hT.ne'

end DTG.GibbsVariational

-- Axiom audit (Project 1 convention): expect only propext, Classical.choice, Quot.sound.
#print axioms DTG.GibbsVariational.free_energy_decomposition
#print axioms DTG.GibbsVariational.KL_nonneg
#print axioms DTG.GibbsVariational.gibbs_variational
#print axioms DTG.GibbsVariational.gibbs_attains
#print axioms DTG.GibbsVariational.gibbs_variational_eq_iff
