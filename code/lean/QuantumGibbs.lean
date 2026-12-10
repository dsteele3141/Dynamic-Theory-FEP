/-
  DTG — quantum Gibbs variational principle via Klein's inequality
  (Project 2 / Paper A; doc 43; quantum counterpart of GibbsVariational*.lean, docs 29 and 42).

  Finite-dimensional Hilbert space ℂⁿ, Hamiltonian H (Hermitian), density matrix ρ
  (positive semidefinite, Tr ρ = 1), temperature T > 0. With E = eigenvalues of H,
      F[ρ] = Re Tr(ρH) + T · Re Tr(ρ log ρ)  ≥  −T ln Z,   Z = Σⱼ exp(−Eⱼ/T)   (doc 31's F_q).
  Route:
    (1) klein_real — Klein's inequality for a doubly stochastic weight matrix wᵢⱼ:
        Σᵢⱼ wᵢⱼ (pᵢ ln pᵢ − pᵢ ln qⱼ) ≥ Σ p − Σ q   (from the scalar bound ln x ≤ x − 1);
    (2) trace_spec_mul — for unitaries U, V and real spectra a, b:
        Tr(U diag(a) U† · V diag(b) V†) = Σᵢⱼ aᵢ bⱼ |(U†V)ᵢⱼ|²,  and |(U†V)ᵢⱼ|² is doubly stochastic;
    (3) quantum_gibbs_variational — assemble with Mathlib's spectral theorem and functional
        calculus (log ρ = cfc Real.log ρ). Convention: Real.log 0 = 0, so 0 · log 0 = 0.

  Compile (does not modify the Dynamic-Theory repo):
    cd ~/lean/Dynamic-Theory && lake env lean <path>/QuantumGibbs.lean
-/
import Mathlib.Tactic
import Mathlib.Analysis.Matrix.HermitianFunctionalCalculus
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace DTG.QuantumGibbs

open Matrix Finset
open scoped ComplexOrder

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Scalar Gibbs bound: p ln p − p ln q ≥ p − q for p ≥ 0, q > 0. -/
theorem term_bound (p q : ℝ) (hp : 0 ≤ p) (hq : 0 < q) :
    p - q ≤ p * Real.log p - p * Real.log q := by
  rcases hp.eq_or_lt with h | h
  · subst h; simp; linarith
  · have hl := Real.log_le_sub_one_of_pos (div_pos hq h)
    rw [Real.log_div hq.ne' h.ne'] at hl
    have hm := mul_le_mul_of_nonneg_left hl h.le
    have : p * (q / p - 1) = q - p := by field_simp
    nlinarith [hm, this]

omit [DecidableEq n] in
/-- **Klein's inequality, real core**: for a doubly stochastic weight matrix. -/
theorem klein_real (w : n → n → ℝ) (hw0 : ∀ i j, 0 ≤ w i j)
    (hrow : ∀ i, ∑ j, w i j = 1) (hcol : ∀ j, ∑ i, w i j = 1)
    (p q : n → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ j, 0 < q j) :
    ∑ i, p i - ∑ j, q j ≤ ∑ i, ∑ j, w i j * (p i * Real.log (p i) - p i * Real.log (q j)) := by
  have hP : ∑ i, p i = ∑ i, ∑ j, w i j * p i := by
    refine sum_congr rfl (fun i _ => ?_)
    rw [← sum_mul, hrow i, one_mul]
  have hQ : ∑ j, q j = ∑ i, ∑ j, w i j * q j := by
    rw [sum_comm]
    refine sum_congr rfl (fun j _ => ?_)
    rw [← sum_mul, hcol j, one_mul]
  have h1 : ∑ i, p i - ∑ j, q j = ∑ i, ∑ j, w i j * (p i - q j) := by
    rw [hP, hQ, ← sum_sub_distrib]
    refine sum_congr rfl (fun i _ => ?_)
    rw [← sum_sub_distrib]
    refine sum_congr rfl (fun j _ => ?_)
    ring
  rw [h1]
  refine sum_le_sum (fun i _ => sum_le_sum (fun j _ => ?_))
  exact mul_le_mul_of_nonneg_left (term_bound _ _ (hp i) (hq j)) (hw0 i j)

/-- Matrix with spectrum d in the orthonormal basis given by the columns of U. -/
noncomputable def spec (U : Matrix n n ℂ) (d : n → ℝ) : Matrix n n ℂ :=
  U * diagonal (fun i => (d i : ℂ)) * Uᴴ

/-- Entrywise trace formula: Tr(diag(a) W diag(b) W†) = Σᵢⱼ aᵢ bⱼ |Wᵢⱼ|². -/
theorem trace_diag_conj (W : Matrix n n ℂ) (a b : n → ℝ) :
    trace (diagonal (fun i => (a i : ℂ)) * W * diagonal (fun i => (b i : ℂ)) * Wᴴ) =
      ∑ i, ∑ j, ((a i * b j * Complex.normSq (W i j) : ℝ) : ℂ) := by
  have hX : diagonal (fun i => (a i : ℂ)) * W * diagonal (fun i => (b i : ℂ)) =
      Matrix.of (fun i j => (a i : ℂ) * W i j * b j) := by
    ext i j; simp [Matrix.mul_diagonal, Matrix.diagonal_mul]
  rw [hX]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.of_apply, conjTranspose_apply,
    Complex.star_def]
  refine sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => ?_))
  push_cast
  linear_combination ((a i : ℂ) * (b j : ℂ)) * Complex.mul_conj (W i j)

theorem trace_spec_mul (U V : Matrix n n ℂ) (a b : n → ℝ) :
    trace (spec U a * spec V b) =
      ∑ i, ∑ j, ((a i * b j * Complex.normSq ((Uᴴ * V) i j) : ℝ) : ℂ) := by
  rw [← trace_diag_conj]
  calc trace (spec U a * spec V b)
      = trace (U * (diagonal (fun i => (a i : ℂ)) * Uᴴ * V * diagonal (fun i => (b i : ℂ)) * Vᴴ)) := by
        simp only [spec, Matrix.mul_assoc]
    _ = trace ((diagonal (fun i => (a i : ℂ)) * Uᴴ * V * diagonal (fun i => (b i : ℂ)) * Vᴴ) * U) :=
        trace_mul_comm _ _
    _ = _ := by simp only [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]

/-- |(U†V)ᵢⱼ|² is doubly stochastic for unitaries U, V. -/
theorem overlap_rows (U V : Matrix n n ℂ) (hV : V * Vᴴ = 1) (hU' : Uᴴ * U = 1)
    (i : n) : ∑ j, Complex.normSq ((Uᴴ * V) i j) = 1 := by
  have hW : (Uᴴ * V) * (Uᴴ * V)ᴴ = 1 := by
    rw [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc, ← Matrix.mul_assoc V,
      hV, Matrix.one_mul, hU']
  generalize Uᴴ * V = W at hW ⊢
  have h := congrFun (congrFun hW i) i
  simp only [mul_apply, conjTranspose_apply, one_apply_eq, Complex.star_def, Complex.mul_conj] at h
  exact_mod_cast h

theorem overlap_cols (U V : Matrix n n ℂ) (hU : U * Uᴴ = 1) (hV' : Vᴴ * V = 1)
    (j : n) : ∑ i, Complex.normSq ((Uᴴ * V) i j) = 1 := by
  have hW : (Uᴴ * V)ᴴ * (Uᴴ * V) = 1 := by
    rw [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc, ← Matrix.mul_assoc U,
      hU, Matrix.one_mul, hV']
  generalize Uᴴ * V = W at hW ⊢
  have h := congrFun (congrFun hW j) j
  simp only [mul_apply, conjTranspose_apply, one_apply_eq, Complex.star_def] at h
  have h2 : ∑ i, (Complex.normSq (W i j) : ℂ) = 1 := by
    rw [← h]; refine sum_congr rfl (fun i _ => ?_); rw [mul_comm, Complex.mul_conj]
  exact_mod_cast h2

/-- A Hermitian matrix is `spec` of its eigenvector unitary and eigenvalues. -/
theorem herm_eq_spec {A : Matrix n n ℂ} (hA : A.IsHermitian) :
    A = spec (hA.eigenvectorUnitary : Matrix n n ℂ) hA.eigenvalues := by
  conv_lhs => rw [hA.spectral_theorem]
  simp [spec, Unitary.conjStarAlgAut_apply, Function.comp_def, star_eq_conjTranspose]

theorem cfc_eq_spec {A : Matrix n n ℂ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    cfc f A = spec (hA.eigenvectorUnitary : Matrix n n ℂ) (f ∘ hA.eigenvalues) := by
  rw [hA.cfc_eq, IsHermitian.cfc]
  simp [spec, Unitary.conjStarAlgAut_apply, Function.comp_def, star_eq_conjTranspose]

theorem unitary_facts {A : Matrix n n ℂ} (hA : A.IsHermitian) :
    let U := (hA.eigenvectorUnitary : Matrix n n ℂ); U * Uᴴ = 1 ∧ Uᴴ * U = 1 := by
  intro U
  have h := hA.eigenvectorUnitary.2
  rw [← star_eq_conjTranspose]
  exact ⟨Matrix.mem_unitaryGroup_iff.mp h, Matrix.mem_unitaryGroup_iff'.mp h⟩

/-- Partition function for a real spectrum E. -/
noncomputable def Zs (E : n → ℝ) (T : ℝ) : ℝ := ∑ j, Real.exp (-E j / T)

/-- Partition function from the eigenvalues of H. -/
noncomputable def Z {H : Matrix n n ℂ} (hH : H.IsHermitian) (T : ℝ) : ℝ := Zs hH.eigenvalues T

/-- Quantum free energy F[ρ] = Re Tr(ρH) + T · Re Tr(ρ log ρ)  (doc 31's F_q). -/
noncomputable def freeEnergy (H ρ : Matrix n n ℂ) (T : ℝ) : ℝ :=
  (trace (ρ * H)).re + T * (trace (ρ * cfc Real.log ρ)).re

/-- Core inequality in spectral form (unitaries U, V; spectra p of ρ and E of H). -/
theorem core [Nonempty n] (U V : Matrix n n ℂ) (hU : U * Uᴴ = 1) (hU' : Uᴴ * U = 1)
    (hV : V * Vᴴ = 1) (hV' : Vᴴ * V = 1) (p E : n → ℝ) (hp : ∀ i, 0 ≤ p i)
    (hpsum : ∑ i, p i = 1) {T : ℝ} (hT : 0 < T) :
    -T * Real.log (Zs E T) ≤
      (trace (spec U p * spec V E)).re + T * (trace (spec U p * spec U (Real.log ∘ p))).re := by
  have hZpos : 0 < Zs E T := sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
  have hρH : (trace (spec U p * spec V E)).re =
      ∑ i, ∑ j, p i * E j * Complex.normSq ((Uᴴ * V) i j) := by
    rw [trace_spec_mul]; simp [Complex.re_sum]
  have hρlog : (trace (spec U p * spec U (Real.log ∘ p))).re = ∑ i, p i * Real.log (p i) := by
    rw [trace_spec_mul, hU']
    simp [Complex.re_sum, Matrix.one_apply, apply_ite]
  rw [hρH, hρlog]
  set w : n → n → ℝ := fun i j => Complex.normSq ((Uᴴ * V) i j) with hw
  set q : n → ℝ := fun j => Real.exp (-E j / T) / Zs E T with hqdef
  have hq : ∀ j, 0 < q j := fun j => div_pos (Real.exp_pos _) hZpos
  have hqsum : ∑ j, q j = 1 := by
    simp only [q, ← sum_div]; exact div_self hZpos.ne'
  have hlogq : ∀ j, Real.log (q j) = -E j / T - Real.log (Zs E T) := by
    intro j; simp only [q]; rw [Real.log_div (Real.exp_pos _).ne' hZpos.ne', Real.log_exp]
  have hrow : ∀ i, ∑ j, w i j = 1 := overlap_rows U V hV hU'
  have hcol : ∀ j, ∑ i, w i j = 1 := overlap_cols U V hU hV'
  have hK := klein_real w (fun i j => Complex.normSq_nonneg _) hrow hcol p q hp hq
  rw [hpsum, hqsum, sub_self] at hK
  have key : ∀ i, ∑ j, w i j * (p i * Real.log (p i) - p i * Real.log (q j)) =
      p i * Real.log (p i) + (∑ j, p i * E j * w i j) / T + p i * Real.log (Zs E T) := by
    intro i
    have hj : ∀ j, w i j * (p i * Real.log (p i) - p i * Real.log (q j)) =
        w i j * (p i * Real.log (p i)) + (p i * E j * w i j) / T +
          w i j * (p i * Real.log (Zs E T)) := by
      intro j; rw [hlogq j]; field_simp; ring
    rw [sum_congr rfl (fun j _ => hj j), sum_add_distrib, sum_add_distrib, ← sum_mul, ← sum_div,
      ← sum_mul, hrow i]
    ring
  rw [sum_congr rfl (fun i _ => key i), sum_add_distrib, sum_add_distrib, ← sum_div, ← sum_mul,
    hpsum] at hK
  have h2 := mul_le_mul_of_nonneg_left hK hT.le
  rw [mul_zero, mul_add, mul_add, mul_div_cancel₀ _ hT.ne'] at h2
  linarith

/-- **Quantum Gibbs variational principle**: F[ρ] ≥ −T ln Z for every density matrix ρ. -/
theorem quantum_gibbs_variational [Nonempty n] {H ρ : Matrix n n ℂ} (hH : H.IsHermitian)
    (hρ : ρ.PosSemidef) (htr : ρ.trace = 1) {T : ℝ} (hT : 0 < T) :
    -T * Real.log (Z hH T) ≤ freeEnergy H ρ T := by
  obtain ⟨hU, hU'⟩ := unitary_facts hρ.1
  obtain ⟨hV, hV'⟩ := unitary_facts hH
  have hpsum : ∑ i, hρ.1.eigenvalues i = 1 := by
    have h := hρ.1.trace_eq_sum_eigenvalues
    rw [htr] at h
    have h' : ((∑ i, hρ.1.eigenvalues i : ℝ) : ℂ) = 1 := by push_cast; exact h.symm
    exact_mod_cast h'
  have e1 : ρ * H = spec (hρ.1.eigenvectorUnitary : Matrix n n ℂ) hρ.1.eigenvalues *
      spec (hH.eigenvectorUnitary : Matrix n n ℂ) hH.eigenvalues :=
    congrArg₂ (· * ·) (herm_eq_spec hρ.1) (herm_eq_spec hH)
  have e2 : ρ * cfc Real.log ρ = spec (hρ.1.eigenvectorUnitary : Matrix n n ℂ) hρ.1.eigenvalues *
      spec (hρ.1.eigenvectorUnitary : Matrix n n ℂ) (Real.log ∘ hρ.1.eigenvalues) :=
    congrArg₂ (· * ·) (herm_eq_spec hρ.1) (cfc_eq_spec hρ.1 Real.log)
  unfold freeEnergy Z
  rw [e1, e2]
  exact core _ _ hU hU' hV hV' _ _ (fun i => hρ.eigenvalues_nonneg i) hpsum hT

#print axioms quantum_gibbs_variational

end DTG.QuantumGibbs
