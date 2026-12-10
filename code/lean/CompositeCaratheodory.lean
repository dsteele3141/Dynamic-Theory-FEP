/-
  DTG — composite Carathéodory: thermal + kinetic integrating factor
  (Project 2 / Paper A; docs 20–21).

  Extends DT v1.0 Layer 1 T1.1 (`Layer1/Lean/T1_1_Universality.lean`, check C2), which
  proves from pairwise composite-consistency that the log integrating factor of every
  system has the universal product form  ln λ_i(q̇, σ) = Φ(q̇) + f_i(σ).

  Here a system has BOTH a kinetic variable u (velocity, DT's role for empirical
  temperature) and a thermal variable θ (empirical temperature). The same argument run in
  each variable — with bodies at different temperatures counted as members of the kinetic
  family, and bodies at different velocities counted as members of the thermal family —
  forces
        ln λ_i(u, θ, σ) = Φ(u) + τ(θ) + g_i(σ),
  i.e. λ = φ(u) · T(θ) · g_i(σ): the universal integrating factor is the PRODUCT of the
  velocity factor and the absolute temperature. With DT's φ(u) = √(1 − u²/c²) this is the
  Planck–Einstein temperature of a moving body, T(u) = T_rest · √(1 − u²/c²), with entropy
  velocity-independent.

  Compile (does not modify the Dynamic-Theory repo):
    cd ~/lean/Dynamic-Theory && lake env lean <path>/CompositeCaratheodory.lean
-/
import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace DTG.CompositeCaratheodory

variable {ι : Type*}

/-- **Kinetic composite-consistency** (T1.1's hypothesis, with temperature as part of the
    family index): composing any body (i at temperature θ) with any other (j at θ'), the
    velocity increment of ln λ is the same for both. -/
def KineticConsistent (L : ι → ℝ → ℝ → ℝ → ℝ) : Prop :=
  ∀ (i j : ι) (a b θ θ' s t : ℝ), L i a θ s - L j a θ' t = L i b θ s - L j b θ' t

/-- **Thermal composite-consistency** (classical Carathéodory / zeroth law, with velocity as
    part of the family index): the temperature increment of ln λ is the same for any two
    bodies, whatever their velocities. -/
def ThermalConsistent (L : ι → ℝ → ℝ → ℝ → ℝ) : Prop :=
  ∀ (i j : ι) (α β u u' s t : ℝ), L i u α s - L j u' α t = L i u β s - L j u' β t

variable {L : ι → ℝ → ℝ → ℝ → ℝ}

/-- The velocity increment is universal: independent of system, temperature and state. -/
theorem kinetic_increment_universal (H : KineticConsistent L) (i j : ι) (a b θ θ' s t : ℝ) :
    L i a θ s - L i b θ s = L j a θ' t - L j b θ' t := by
  have h := H i j a b θ θ' s t; linarith

/-- The temperature increment is universal: independent of system, velocity and state. -/
theorem thermal_increment_universal (H : ThermalConsistent L) (i j : ι) (α β u u' s t : ℝ) :
    L i u α s - L i u β s = L j u' α t - L j u' β t := by
  have h := H i j α β u u' s t; linarith

/-- **Composite additive form.** Kinetic and thermal composite-consistency together force
    ln λ_i(u, θ, σ) = Φ(u) + τ(θ) + g_i(σ) for every system i. -/
theorem composite_additive_form (HK : KineticConsistent L) (HT : ThermalConsistent L)
    (i₀ : ι) (s₀ : ℝ) :
    ∃ (Φ τ : ℝ → ℝ) (g : ι → ℝ → ℝ), ∀ i u θ s, L i u θ s = Φ u + τ θ + g i s := by
  refine ⟨fun u => L i₀ u 0 s₀ - L i₀ 0 0 s₀, fun θ => L i₀ 0 θ s₀ - L i₀ 0 0 s₀,
          fun i s => L i 0 0 s, ?_⟩
  intro i u θ s
  have hk := HK i i₀ u 0 θ 0 s s₀
  have ht := HT i i₀ θ 0 0 0 s s₀
  simp only
  linarith

/-- **Converse (characterisation).** The additive form implies both consistency conditions,
    so the two hypotheses are exactly right — neither weaker nor stronger is needed. -/
theorem additive_form_implies_consistent (Φ τ : ℝ → ℝ) (g : ι → ℝ → ℝ)
    (hL : ∀ i u θ s, L i u θ s = Φ u + τ θ + g i s) :
    KineticConsistent L ∧ ThermalConsistent L := by
  constructor
  · intro i j a b θ θ' s t; rw [hL, hL, hL, hL]; ring
  · intro i j α β u u' s t; rw [hL, hL, hL, hL]; ring

/-- **Composite product form.** Exponentiating: λ_i(u, θ, σ) = φ(u) · T(θ) · g_i(σ) with all
    three factors strictly positive — the universal integrating factor is the product of the
    velocity factor and the absolute temperature. -/
theorem composite_product_form (HK : KineticConsistent L) (HT : ThermalConsistent L)
    (i₀ : ι) (s₀ : ℝ) :
    ∃ (φ T : ℝ → ℝ) (g : ι → ℝ → ℝ),
      (∀ u, 0 < φ u) ∧ (∀ θ, 0 < T θ) ∧ (∀ i s, 0 < g i s) ∧
      ∀ i u θ s, Real.exp (L i u θ s) = φ u * T θ * g i s := by
  obtain ⟨Φ, τ, g, hL⟩ := composite_additive_form HK HT i₀ s₀
  refine ⟨fun u => Real.exp (Φ u), fun θ => Real.exp (τ θ), fun i s => Real.exp (g i s),
          fun u => Real.exp_pos _, fun θ => Real.exp_pos _, fun i s => Real.exp_pos _, ?_⟩
  intro i u θ s
  rw [hL, Real.exp_add, Real.exp_add]

/-- **Temperature of a moving body.** With the product form, the integrating temperature of
    a body at rest temperature T₀ moving at u is T₀ · φ(u)/φ(0); the ratio
    T(u)/T(0) = φ(u)/φ(0) is the SAME for every body and every rest temperature. -/
theorem moving_temperature_ratio_universal (φ T : ℝ → ℝ) (hT : ∀ θ, T θ ≠ 0)
    (u θ θ' : ℝ) :
    (φ u * T θ) / (φ 0 * T θ) = (φ u * T θ') / (φ 0 * T θ') := by
  rw [mul_div_mul_right _ _ (hT θ), mul_div_mul_right _ _ (hT θ')]

/-- **Planck–Einstein form.** With DT's velocity factor φ(u) = √(1 − u²/c²) (SI T1.2/T2;
    φ(0) = 1), the moving-body temperature is T_rest · √(1 − u²/c²). -/
theorem planck_einstein (c Trest u : ℝ) :
    let φ : ℝ → ℝ := fun v => Real.sqrt (1 - v ^ 2 / c ^ 2)
    Trest * φ u / φ 0 = Trest * Real.sqrt (1 - u ^ 2 / c ^ 2) := by
  intro φ
  simp [φ]

/-- **At the absolute speed the moving-body temperature vanishes** (DT's φ(c) = 0, the
    no-energy-exchange speed of T1.2) — the Planck–Einstein behaviour. An Ott-type factor
    1/φ, or Landsberg's invariant factor 1, cannot vanish there. -/
theorem temperature_vanishes_at_c (c Trest : ℝ) (hc : c ≠ 0) :
    Trest * Real.sqrt (1 - c ^ 2 / c ^ 2) = 0 := by
  have : c ^ 2 / c ^ 2 = 1 := div_self (pow_ne_zero 2 hc)
  rw [this]; simp

/-- **Entropy is velocity-independent.** With λ = φ(u) T(θ) g(σ), heat at the moving-body
    temperature, δQ = (φ u · T θ) · dS with dS = g(σ) dσ, gives back the full exchange
    λ dσ: the entropy differential carries no velocity (or temperature) dependence — the
    Planck–Einstein trio (S invariant, δQ ∝ φ, T ∝ φ). -/
theorem heat_over_moving_temperature (φu Tθ gσ dσ : ℝ) (h : φu * Tθ ≠ 0) :
    (φu * Tθ * gσ * dσ) / (φu * Tθ) = gσ * dσ := by
  rw [show φu * Tθ * gσ * dσ = (φu * Tθ) * (gσ * dσ) by ring]
  exact mul_div_cancel_left₀ _ h

/-! ## Revised hypotheses (2026-10-03): only physically realisable composites

  Covariant thermodynamics (van Kampen; Israel): two bodies are in thermal equilibrium only
  if their inverse-temperature 4-vectors are equal, β₁^μ = β₂^μ — equal rest temperature AND
  a common rest frame. `ThermalConsistent` above composes bodies at DIFFERENT velocities,
  which are not equilibrium states. The revised hypotheses use only:
  * composites of bodies sharing velocity AND temperature (common β^μ), and
  * a SINGLE-BODY property: the velocity dependence of a body's integrating factor does not
    depend on its temperature (DT T1.2's universality extended to temperature; implied by
    Lorentz covariance of β^μ).
  The two hypothesis sets are proved EQUIVALENT (both ⇔ the additive form), so all results
  above stand; only their physical justification changes. -/

/-- **Equilibrium composite-consistency**: composites only of bodies at a COMMON velocity and
    COMMON temperature (equal β^μ) — the physically realisable equilibria. -/
def EquilibriumConsistent (L : ι → ℝ → ℝ → ℝ → ℝ) : Prop :=
  ∀ (i j : ι) (u θ u' θ' s t : ℝ), L i u θ s - L j u θ t = L i u' θ' s - L j u' θ' t

/-- **Single-body temperature-independence of the kinetic factor**: for ONE body in one
    state, the velocity increment of ln λ is the same at every temperature. No composite of
    bodies in relative motion is involved. -/
def KineticTempIndependent (L : ι → ℝ → ℝ → ℝ → ℝ) : Prop :=
  ∀ (i : ι) (a b θ θ' s : ℝ), L i a θ s - L i b θ s = L i a θ' s - L i b θ' s

/-- Equilibrium consistency alone gives a universal JOINT envelope Ψ(u, θ) — not yet
    separated into velocity and temperature parts. -/
theorem joint_form (HE : EquilibriumConsistent L) (i₀ : ι) (s₀ : ℝ) :
    ∃ (Ψ : ℝ → ℝ → ℝ) (g : ι → ℝ → ℝ), ∀ i u θ s, L i u θ s = Ψ u θ + g i s := by
  refine ⟨fun u θ => L i₀ u θ s₀, fun i s => L i 0 0 s - L i₀ 0 0 s₀, ?_⟩
  intro i u θ s
  have he := HE i i₀ u θ 0 0 s s₀
  simp only
  linarith

/-- **Composite additive form from the revised (realisable) hypotheses.** -/
theorem composite_additive_form_v2 (HE : EquilibriumConsistent L) (HK : KineticTempIndependent L)
    (i₀ : ι) (s₀ : ℝ) :
    ∃ (Φ τ : ℝ → ℝ) (g : ι → ℝ → ℝ), ∀ i u θ s, L i u θ s = Φ u + τ θ + g i s := by
  refine ⟨fun u => L i₀ u 0 s₀ - L i₀ 0 0 s₀, fun θ => L i₀ 0 θ s₀,
          fun i s => L i 0 0 s - L i₀ 0 0 s₀, ?_⟩
  intro i u θ s
  have he := HE i i₀ u θ 0 0 s s₀
  have hk := HK i₀ u 0 θ 0 s₀
  simp only
  linarith

/-- Converse: the additive form implies the revised hypotheses. -/
theorem additive_form_implies_v2 (Φ τ : ℝ → ℝ) (g : ι → ℝ → ℝ)
    (hL : ∀ i u θ s, L i u θ s = Φ u + τ θ + g i s) :
    EquilibriumConsistent L ∧ KineticTempIndependent L := by
  constructor
  · intro i j u θ u' θ' s t; rw [hL, hL, hL, hL]; ring
  · intro i a b θ θ' s; rw [hL, hL, hL, hL]; ring

/-- **Equivalence of the two hypothesis sets.** The original (which composes bodies in
    relative motion) and the revised (realisable equilibria + single-body property) are
    mathematically equivalent — so every result proved from the original stands. -/
theorem hypotheses_equivalent [Nonempty ι] :
    (KineticConsistent L ∧ ThermalConsistent L) ↔
      (EquilibriumConsistent L ∧ KineticTempIndependent L) := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  constructor
  · rintro ⟨HK, HT⟩
    obtain ⟨Φ, τ, g, hL⟩ := composite_additive_form HK HT i₀ 0
    exact additive_form_implies_v2 Φ τ g hL
  · rintro ⟨HE, HKT⟩
    obtain ⟨Φ, τ, g, hL⟩ := composite_additive_form_v2 HE HKT i₀ 0
    exact additive_form_implies_consistent Φ τ g hL

/-- **Covariance implies the single-body hypothesis.** If the observer-frame integrating
    factor is 1/β⁰ = T(θ)·φ(u) (inverse-temperature 4-vector, doc 23), then
    `KineticTempIndependent` holds automatically. -/
theorem covariance_implies_temp_independence (φ T : ℝ → ℝ) (g : ι → ℝ → ℝ)
    (hφ : ∀ u, 0 < φ u) (hT : ∀ θ, 0 < T θ)
    (hL : ∀ i u θ s, L i u θ s = Real.log (T θ * φ u) + g i s) :
    KineticTempIndependent L := by
  intro i a b θ θ' s
  rw [hL, hL, hL, hL, Real.log_mul (hT θ).ne' (hφ a).ne', Real.log_mul (hT θ).ne' (hφ b).ne',
      Real.log_mul (hT θ').ne' (hφ a).ne', Real.log_mul (hT θ').ne' (hφ b).ne']
  ring

end DTG.CompositeCaratheodory

-- Axiom audit (Project 1 convention): expect only propext, Classical.choice, Quot.sound.
#print axioms DTG.CompositeCaratheodory.composite_additive_form
#print axioms DTG.CompositeCaratheodory.additive_form_implies_consistent
#print axioms DTG.CompositeCaratheodory.composite_product_form
#print axioms DTG.CompositeCaratheodory.moving_temperature_ratio_universal
#print axioms DTG.CompositeCaratheodory.planck_einstein
#print axioms DTG.CompositeCaratheodory.temperature_vanishes_at_c
#print axioms DTG.CompositeCaratheodory.heat_over_moving_temperature
#print axioms DTG.CompositeCaratheodory.joint_form
#print axioms DTG.CompositeCaratheodory.composite_additive_form_v2
#print axioms DTG.CompositeCaratheodory.additive_form_implies_v2
#print axioms DTG.CompositeCaratheodory.hypotheses_equivalent
#print axioms DTG.CompositeCaratheodory.covariance_implies_temp_independence
