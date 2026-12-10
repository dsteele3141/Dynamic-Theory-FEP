/-
  DTG — the Gibbs variational principle, continuous (measure-theoretic) version
  (Project 2 / Paper A; doc 42; extends GibbsVariational.lean, doc 29).

  State space α with a σ-finite reference measure ρ (e.g. Lebesgue on phase space), energy
  E : α → ℝ, temperature T > 0. For a probability measure μ ≪ ρ (finite energy, finite
  relative entropy), define
      F[μ] = ∫ E dμ + T ∫ ln(dμ/dρ) dμ,      Z = ∫ exp(−E/T) dρ,
  and the Boltzmann–Gibbs measure g = ρ tilted by −E/T (density exp(−E/T)/Z w.r.t. ρ). Then
      F[μ] = −T ln Z + T · KL(μ ‖ g)          (exact decomposition; doc 08),
      F[μ] ≥ −T ln Z                           (Gibbs variational principle),
      F[μ] = −T ln Z  ↔  μ = g                 (equality iff Gibbs).
  The finite-state file is the special case ρ = counting measure.
  Uses Mathlib's `Measure.tilted`, `llr` and `klDiv` (Gibbs' inequality and its converse).

  Compile (does not modify the Dynamic-Theory repo):
    cd ~/lean/Dynamic-Theory && lake env lean <path>/GibbsVariationalContinuous.lean
-/
import Mathlib.Tactic
import Mathlib.InformationTheory.KullbackLeibler.Basic

namespace DTG.GibbsVariationalContinuous

open MeasureTheory InformationTheory Real

variable {α : Type*} [MeasurableSpace α] (ρ : Measure α) (E : α → ℝ) (T : ℝ)

/-- Partition function Z = ∫ exp(−E/T) dρ. -/
noncomputable def Z : ℝ := ∫ x, exp (-E x / T) ∂ρ

/-- Boltzmann–Gibbs measure: ρ tilted by −E/T. -/
noncomputable def gibbs : Measure α := ρ.tilted (fun x => -E x / T)

/-- Free-energy functional F[μ] = ⟨E⟩_μ + T ∫ ln(dμ/dρ) dμ  (= ⟨E⟩ − T·S relative to ρ). -/
noncomputable def freeEnergy (μ : Measure α) : ℝ :=
  ∫ x, E x ∂μ + T * ∫ x, llr μ ρ x ∂μ

/-- Relative entropy of μ with respect to the Gibbs measure (real-valued form). -/
noncomputable def KLgibbs (μ : Measure α) : ℝ := ∫ x, llr μ (gibbs ρ E T) x ∂μ

variable {ρ E T}
variable [SigmaFinite ρ] (μ : Measure α) [IsProbabilityMeasure μ]

/-- **Exact decomposition** (doc 08, continuous): F[μ] = −T ln Z + T · KL(μ ‖ Gibbs). -/
theorem free_energy_decomposition (hT : T ≠ 0) (hμρ : μ ≪ ρ) (hE : Integrable E μ)
    (hZ : Integrable (fun x => exp (-E x / T)) ρ) (hS : Integrable (llr μ ρ) μ) :
    freeEnergy ρ E T μ = -T * log (Z ρ E T) + T * KLgibbs ρ E T μ := by
  have hf : Integrable (fun x => -E x / T) μ := (hE.neg.div_const T)
  have h := integral_llr_tilted_right (f := fun x => -E x / T) hμρ hf hZ hS
  have hint : ∫ x, -E x / T ∂μ = -(∫ x, E x ∂μ) / T := by
    rw [integral_div, integral_neg]
  unfold freeEnergy KLgibbs gibbs Z
  rw [h, hint]
  field_simp
  ring

variable [NeZero ρ]

omit [SigmaFinite ρ] in
theorem gibbs_isProbability (hZ : Integrable (fun x => exp (-E x / T)) ρ) :
    IsProbabilityMeasure (gibbs ρ E T) :=
  isProbabilityMeasure_tilted hZ

omit [SigmaFinite ρ] [IsProbabilityMeasure μ] [NeZero ρ] in
theorem ac_gibbs (hμρ : μ ≪ ρ) (hZ : Integrable (fun x => exp (-E x / T)) ρ) :
    μ ≪ gibbs ρ E T :=
  hμρ.trans (absolutelyContinuous_tilted hZ)

omit [SigmaFinite ρ] in
/-- KL(μ ‖ Gibbs) as the real part of Mathlib's `klDiv`. -/
theorem KLgibbs_eq_toReal_klDiv (hμρ : μ ≪ ρ) (hZ : Integrable (fun x => exp (-E x / T)) ρ) :
    KLgibbs ρ E T μ = (klDiv μ (gibbs ρ E T)).toReal := by
  haveI := gibbs_isProbability (ρ := ρ) (E := E) (T := T) hZ
  rw [toReal_klDiv_of_measure_eq (ac_gibbs μ hμρ hZ) (by simp [measure_univ])]
  rfl

omit [SigmaFinite ρ] in
/-- **Gibbs' inequality** for the Gibbs measure: KL(μ ‖ Gibbs) ≥ 0. -/
theorem KLgibbs_nonneg (hμρ : μ ≪ ρ) (hZ : Integrable (fun x => exp (-E x / T)) ρ) :
    0 ≤ KLgibbs ρ E T μ := by
  rw [KLgibbs_eq_toReal_klDiv μ hμρ hZ]
  exact ENNReal.toReal_nonneg

/-- **Gibbs variational principle** (continuous): F[μ] ≥ −T ln Z. -/
theorem gibbs_variational (hT : 0 < T) (hμρ : μ ≪ ρ) (hE : Integrable E μ)
    (hZ : Integrable (fun x => exp (-E x / T)) ρ) (hS : Integrable (llr μ ρ) μ) :
    -T * log (Z ρ E T) ≤ freeEnergy ρ E T μ := by
  rw [free_energy_decomposition μ hT.ne' hμρ hE hZ hS]
  have := KLgibbs_nonneg μ hμρ hZ
  nlinarith

/-- **Equality iff Gibbs**: F[μ] = −T ln Z exactly when μ is the Boltzmann–Gibbs measure. -/
theorem gibbs_variational_eq_iff (hT : 0 < T) (hμρ : μ ≪ ρ) (hE : Integrable E μ)
    (hZ : Integrable (fun x => exp (-E x / T)) ρ) (hS : Integrable (llr μ ρ) μ) :
    freeEnergy ρ E T μ = -T * log (Z ρ E T) ↔ μ = gibbs ρ E T := by
  haveI := gibbs_isProbability (ρ := ρ) (E := E) (T := T) hZ
  have hf : Integrable (fun x => -E x / T) μ := (hE.neg.div_const T)
  have hint : Integrable (llr μ (gibbs ρ E T)) μ :=
    integrable_llr_tilted_right (f := fun x => -E x / T) hμρ hf hS hZ
  have hne : klDiv μ (gibbs ρ E T) ≠ ⊤ := klDiv_ne_top (ac_gibbs μ hμρ hZ) hint
  rw [free_energy_decomposition μ hT.ne' hμρ hE hZ hS, KLgibbs_eq_toReal_klDiv μ hμρ hZ,
    ← klDiv_eq_zero_iff]
  constructor
  · intro h
    have h0 : (klDiv μ (gibbs ρ E T)).toReal = 0 := by
      have : T * (klDiv μ (gibbs ρ E T)).toReal = 0 := by linarith
      rcases mul_eq_zero.mp this with h1 | h1
      · exact absurd h1 hT.ne'
      · exact h1
    rcases (ENNReal.toReal_eq_zero_iff _).mp h0 with h1 | h1
    · exact h1
    · exact absurd h1 hne
  · intro h
    rw [h, ENNReal.toReal_zero]
    ring

#print axioms free_energy_decomposition
#print axioms gibbs_variational
#print axioms gibbs_variational_eq_iff

end DTG.GibbsVariationalContinuous
