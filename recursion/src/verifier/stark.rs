use alloc::string::ToString;
use alloc::vec::Vec;
use alloc::{format, vec};

use itertools::Itertools;
use p3_circuit::symbolic::ColumnsTargets;
use p3_circuit::{CircuitBuilder, CircuitBuilderError, NonPrimitiveOpId};
use p3_commit::{Pcs, PolynomialSpace, UnivariateStarkPcs};
use p3_field::{BasedVectorSpace, ExtensionField, Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::logup::LogUpGadget;
use p3_uni_stark::{StarkGenericConfig, Val, validate_degree_bits};

use super::batch_stark::{
    claimed_evaluation_counts, collect_opened_values_circuit, observe_claims_circuit,
};
use super::{ObservableCommitment, VerificationError, recompose_quotient_from_chunks_circuit};
use crate::Target;
use crate::challenger::CircuitChallenger;
use crate::challenger_perm::ChallengerPermConfig;
use crate::input_contract::stark_layout::{
    CommitmentRole, InstanceLayout, MatrixRoute, NativeStarkLayout, checked_power_of_two,
};
use crate::traits::{LookupMetadata, Recursive, RecursiveAir, RecursivePcs};
use crate::transcript::domain_separator_seed;
use crate::types::{
    CommitmentTargets, OpenedValuesTargets, OpenedValuesTargetsWithLookups, ProofTargets,
    StarkChallengeParams, StarkChallenges,
};

/// Type alias for PCS verifier parameters.
type PcsVerifierParams<SC, InputProof, OpeningProof, Comm> =
    <<SC as StarkGenericConfig>::Pcs as RecursivePcs<
        SC,
        InputProof,
        OpeningProof,
        Comm,
        <<SC as StarkGenericConfig>::Pcs as Pcs<
            <SC as StarkGenericConfig>::Challenge,
            <SC as StarkGenericConfig>::Challenger,
        >>::Domain,
    >>::VerifierParams;

type PcsDomain<SC> = <<SC as StarkGenericConfig>::Pcs as Pcs<
    <SC as StarkGenericConfig>::Challenge,
    <SC as StarkGenericConfig>::Challenger,
>>::Domain;

/// Derive and validate the native uni-STARK opening layout without allocating
/// targets or touching a challenger.
pub(crate) fn plan_uni_native_layout<SC, A>(
    config: &SC,
    air: &A,
    proof: &p3_uni_stark::Proof<SC>,
    public_value_count: usize,
    preprocessed_commit: Option<&<SC::Pcs as Pcs<SC::Challenge, SC::Challenger>>::Commitment>,
) -> Result<NativeStarkLayout<'static>, VerificationError>
where
    SC: StarkGenericConfig,
    A: RecursiveAir<Val<SC>, SC::Challenge, LogUpGadget>,
    Val<SC>: PrimeField64,
    SC::Challenge: ExtensionField<Val<SC>> + PrimeCharacteristicRing,
{
    plan_uni_native_layout_with_policy(
        config.is_zk(),
        config.pcs().log_min_trace_height(),
        config.pcs().log_max_trace_height(),
        air,
        proof,
        public_value_count,
        preprocessed_commit,
    )
}

pub(crate) fn plan_uni_native_layout_with_policy<SC, A>(
    is_zk: usize,
    log_min_trace_height: usize,
    log_max_lde_height: usize,
    air: &A,
    proof: &p3_uni_stark::Proof<SC>,
    public_value_count: usize,
    preprocessed_commit: Option<&<SC::Pcs as Pcs<SC::Challenge, SC::Challenger>>::Commitment>,
) -> Result<NativeStarkLayout<'static>, VerificationError>
where
    SC: StarkGenericConfig,
    A: RecursiveAir<Val<SC>, SC::Challenge, LogUpGadget>,
    Val<SC>: PrimeField64,
    SC::Challenge: ExtensionField<Val<SC>> + PrimeCharacteristicRing,
{
    if air.expected_public_input_count() != Some(public_value_count) {
        return Err(VerificationError::InvalidProofShape(
            "uni-STARK public input count disagrees with the AIR".into(),
        ));
    }
    let degree_bits = proof.degree_bits;
    validate_degree_bits(
        None,
        degree_bits,
        is_zk,
        log_min_trace_height,
        log_max_lde_height,
    )
    .map_err(|error| VerificationError::InvalidProofShape(error.to_string()))?;
    let base_log = degree_bits.checked_sub(is_zk).ok_or_else(|| {
        VerificationError::InvalidProofShape(
            "extended degree smaller than zk adjustment".to_string(),
        )
    })?;
    let opened = &proof.opened_values;
    let preprocessed_width = opened.preprocessed_local().map_or(0, <[_]>::len);
    if (preprocessed_width != 0) != preprocessed_commit.is_some() {
        return Err(VerificationError::InvalidProofShape(
            "preprocessed commitment presence disagrees with its opening".into(),
        ));
    }
    if air.declares_interactions(preprocessed_width) {
        return Err(VerificationError::InvalidProofShape(
            "uni-stark recursive verifier does not support AIR lookup interactions".into(),
        ));
    }
    let log_quotient_degree = air.get_log_num_quotient_chunks(
        preprocessed_width,
        checked_power_of_two(base_log)
            .map_err(|error| VerificationError::InvalidProofShape(error.to_string()))?,
        &[],
        is_zk,
        &LogUpGadget,
    );
    let quotient_log = log_quotient_degree
        .checked_add(is_zk)
        .ok_or_else(|| VerificationError::InvalidProofShape("quotient log overflows".into()))?;
    let quotient_chunks = checked_power_of_two(quotient_log)
        .map_err(|error| VerificationError::InvalidProofShape(error.to_string()))?;
    let expected_trace_next = air.width() * usize::from(air.opens_trace_next());
    let expected_pre_next = preprocessed_width * usize::from(air.opens_preprocessed_next());
    if opened.trace_local.len() != air.width()
        || opened.trace_next.as_ref().map_or(0, Vec::len) != expected_trace_next
        || opened.preprocessed_next().map_or(0, <[_]>::len) != expected_pre_next
        || opened.quotient_chunks.len() != quotient_chunks
        || opened
            .quotient_chunks
            .iter()
            .any(|chunk| chunk.len() != SC::Challenge::DIMENSION)
        || opened
            .random
            .as_ref()
            .is_some_and(|values| values.len() != SC::Challenge::DIMENSION)
    {
        return Err(VerificationError::InvalidProofShape(
            "uni-STARK openings disagree with the trusted layout".into(),
        ));
    }
    if (proof.commitments.random.is_some() != (is_zk != 0))
        || (opened.random.is_some() != (is_zk != 0))
    {
        return Err(VerificationError::RandomizationError);
    }
    NativeStarkLayout::new(
        vec![InstanceLayout {
            ext_log: degree_bits,
            base_log,
            challenge_width: SC::Challenge::DIMENSION,
            trace_width: air.width(),
            trace_next: air.opens_trace_next(),
            pre_width: preprocessed_width,
            pre_next: air.opens_preprocessed_next(),
            quotient_log: log_quotient_degree,
            quotient_chunks,
            permutation_width: 0,
        }],
        if preprocessed_width == 0 { &[] } else { &[0] },
        proof.commitments.random.is_some(),
        preprocessed_width != 0,
        false,
    )
    .map(|layout| layout.to_owned_layout())
    .map_err(|error| VerificationError::InvalidProofShape(error.to_string()))
}

/// Verifies a STARK proof within a circuit.
///
/// This function adds constraints to the circuit builder that verify a STARK proof.
///
/// # Parameters
/// - `config`: STARK configuration including PCS and challenger
/// - `air`: The Algebraic Intermediate Representation defining the computation
/// - `circuit`: Circuit builder to add verification constraints to
/// - `proof_targets`: Recursive representation of the proof
/// - `public_values`: Public input targets
/// - `pcs_params`: PCS-specific verifier parameters (e.g. FRI's log blowup / final poly size)
///
/// # Returns
/// `Ok(Vec<NonPrimitiveOpId>)` containing operation IDs that require private data
/// (e.g., Merkle sibling values for MMCS verification). The caller must set
/// private data for these operations before running the circuit.
/// `Err` if there was a structural error.
#[allow(clippy::too_many_arguments)]
pub fn verify_p3_uni_proof_circuit<
    A,
    SC: StarkGenericConfig,
    Comm: Recursive<
            SC::Challenge,
            Input = <SC::Pcs as Pcs<SC::Challenge, SC::Challenger>>::Commitment,
        > + Clone
        + ObservableCommitment,
    InputProof: Recursive<SC::Challenge>,
    OpeningProof: Recursive<SC::Challenge>,
    CP: ChallengerPermConfig,
    const WIDTH: usize,
    const RATE: usize,
>(
    config: &SC,
    air: &A,
    circuit: &mut CircuitBuilder<SC::Challenge>,
    proof_targets: &ProofTargets<SC, Comm, OpeningProof>,
    public_values: &[Target],
    preprocessed_commit: &Option<Comm>,
    pcs_params: &PcsVerifierParams<SC, InputProof, OpeningProof, Comm>,
    challenger_perm_config: CP,
) -> Result<Vec<NonPrimitiveOpId>, VerificationError>
where
    A: RecursiveAir<Val<SC>, SC::Challenge, LogUpGadget>,
    <SC as StarkGenericConfig>::Pcs: RecursivePcs<
            SC,
            InputProof,
            OpeningProof,
            Comm,
            <SC::Pcs as Pcs<SC::Challenge, SC::Challenger>>::Domain,
        >,
    Val<SC>: PrimeField64,
    SC::Challenge: ExtensionField<Val<SC>> + PrimeCharacteristicRing,
{
    let ProofTargets {
        commitments_targets:
            CommitmentTargets {
                trace_targets,
                quotient_chunks_targets,
                random_commit,
                ..
            },
        opened_values_targets,
        opening_proof,
        ood_pow_witness: _,
        degree_bits,
    } = proof_targets;

    let OpenedValuesTargets {
        trace_local_targets: opened_trace_local_targets,
        trace_next_targets: opened_trace_next_targets,
        preprocessed_local_targets: opt_opened_preprocessed_local_targets,
        preprocessed_next_targets: opt_opened_preprocessed_next_targets,
        quotient_chunks_targets: opened_quotient_chunks_targets,
        random_targets: opened_random,
        ..
    } = opened_values_targets;

    // `degree_bits` feeds `1 << degree_bits` below; validate bounds up front (parity with
    // native p3-uni-stark) instead of shift-overflowing or building a degenerate domain
    // from a crafted proof.
    let pcs = config.pcs();
    validate_degree_bits(
        None,
        *degree_bits,
        config.is_zk(),
        pcs.log_min_trace_height(),
        pcs.log_max_trace_height(),
    )
    .map_err(|e| VerificationError::InvalidProofShape(e.to_string()))?;

    let degree = 1 << degree_bits;
    let lookup_gadget = LogUpGadget {};
    let preprocessed_width = opt_opened_preprocessed_local_targets
        .as_ref()
        .map_or(0, |p| p.len());

    // Lookups are not supported for recursive single STARK verification: the AIR
    // is evaluated below with empty lookup contexts, which does not enforce any
    // lookup argument. Reject AIRs that declare interactions rather than verifying
    // them with their lookups silently unenforced.
    if air.declares_interactions(preprocessed_width) {
        return Err(VerificationError::InvalidProofShape(
            "uni-stark recursive verifier does not support AIRs with lookup interactions"
                .to_string(),
        ));
    }

    // Lookups are not supported for recursive single STARK verification.
    let log_quotient_degree = A::get_log_num_quotient_chunks(
        air,
        preprocessed_width,
        degree >> config.is_zk(),
        &[],
        config.is_zk(),
        &lookup_gadget,
    );
    let quotient_degree = 1 << (log_quotient_degree + config.is_zk());

    let trace_domain = pcs.natural_domain_for_degree(degree);
    let init_trace_domain = pcs.natural_domain_for_degree(degree >> (config.is_zk()));

    let quotient_domain =
        pcs.create_disjoint_domain(trace_domain, 1 << (degree_bits + log_quotient_degree));
    let quotient_chunks_domains = pcs.split_domains(&quotient_domain, quotient_degree);

    let randomized_quotient_chunks_domains = quotient_chunks_domains
        .iter()
        .map(|domain| pcs.natural_domain_for_degree(pcs.size(domain) << (config.is_zk())))
        .collect_vec();

    // Validate OOD proof-of-work difficulty fits strictly within the base field bit width
    // (2^bits < |F| and fits in a machine word).
    let ood_pow_bits = config.ood_proof_of_work_bits();
    if ood_pow_bits >= Val::<SC>::bits()
        || ood_pow_bits >= usize::BITS as usize
        || 1u64
            .checked_shl(ood_pow_bits as u32)
            .is_none_or(|range| range >= Val::<SC>::ORDER_U64)
    {
        return Err(VerificationError::InvalidProofShape(
            "recursive uni-STARK OOD proof of work exceeds base field bit width".to_string(),
        ));
    }

    // Validate ZK randomization consistency
    if (opened_random.is_some() != SC::Pcs::ZK) || (random_commit.is_some() != SC::Pcs::ZK) {
        return Err(VerificationError::RandomizationError);
    }

    // Validate proof shape
    validate_proof_shape::<A, SC, Comm>(
        air,
        opened_values_targets,
        preprocessed_width,
        preprocessed_commit,
        quotient_degree,
    )?;

    let layout = NativeStarkLayout::new(
        vec![InstanceLayout {
            ext_log: *degree_bits,
            base_log: degree_bits.checked_sub(config.is_zk()).ok_or_else(|| {
                VerificationError::InvalidProofShape(
                    "extended degree smaller than zk adjustment".to_string(),
                )
            })?,
            challenge_width: SC::Challenge::DIMENSION,
            trace_width: A::width(air),
            trace_next: air.opens_trace_next(),
            pre_width: preprocessed_width,
            pre_next: air.opens_preprocessed_next(),
            quotient_log: log_quotient_degree,
            quotient_chunks: quotient_degree,
            permutation_width: 0,
        }],
        if preprocessed_width > 0 { &[0] } else { &[] },
        random_commit.is_some(),
        preprocessed_width > 0,
        false,
    )
    .map_err(|error| VerificationError::InvalidProofShape(error.to_string()))?;

    // Generate all challenges (alpha, zeta, zeta_next, PCS challenges). The
    // opening layout determines the native order of claims absorbed by FRI.
    let (challenge_targets, mut challenger) =
        get_circuit_challenges::<A, SC, Comm, InputProof, OpeningProof, CP, WIDTH, RATE>(
            air,
            config,
            proof_targets,
            public_values,
            preprocessed_width,
            quotient_degree,
            preprocessed_commit,
            &init_trace_domain,
            &layout,
            circuit,
            pcs_params,
            challenger_perm_config,
        )?;

    let alpha = challenge_targets[0];
    let zeta = challenge_targets[1];
    let zeta_next = challenge_targets[2];

    // Prepare commitments with their opening points for PCS verification
    let mut coms_to_verify = Vec::with_capacity(layout.commitment_count());
    for matrix in layout.matrices(CommitmentRole::Random) {
        let MatrixRoute::Random { .. } = matrix.route else {
            unreachable!("random planner emits only random routes")
        };
        let random_values = opened_random
            .as_ref()
            .ok_or(VerificationError::RandomizationError)?;
        coms_to_verify.push((
            random_commit
                .clone()
                .ok_or(VerificationError::RandomizationError)?,
            vec![(trace_domain, vec![(zeta, random_values.clone())])],
        ));
    }
    for matrix in layout.matrices(CommitmentRole::Trace) {
        let MatrixRoute::Trace { .. } = matrix.route else {
            unreachable!("trace planner emits only trace routes")
        };
        let mut points = vec![(zeta, opened_trace_local_targets.clone())];
        if matrix.point_count == 2 {
            points.push((zeta_next, opened_trace_next_targets.clone()));
        }
        coms_to_verify.push((trace_targets.clone(), vec![(trace_domain, points)]));
    }
    let quotient_matrices: Vec<_> = layout.matrices(CommitmentRole::Quotient).collect();
    if quotient_matrices.len() != opened_quotient_chunks_targets.len()
        || quotient_matrices.len() != randomized_quotient_chunks_domains.len()
    {
        return Err(VerificationError::InvalidProofShape(
            "Randomized quotient chunks length mismatch".to_string(),
        ));
    }
    let quotient_points = quotient_matrices
        .into_iter()
        .zip(randomized_quotient_chunks_domains.iter())
        .map(|(matrix, domain)| {
            let MatrixRoute::Quotient { chunk, .. } = matrix.route else {
                unreachable!("quotient planner emits only quotient routes")
            };
            (
                *domain,
                vec![(zeta, opened_quotient_chunks_targets[chunk].clone())],
            )
        })
        .collect();
    coms_to_verify.push((quotient_chunks_targets.clone(), quotient_points));
    for matrix in layout.matrices(CommitmentRole::Preprocessed) {
        let MatrixRoute::Preprocessed { .. } = matrix.route else {
            unreachable!("preprocessed planner emits only preprocessed routes")
        };
        let local = opt_opened_preprocessed_local_targets
            .clone()
            .ok_or_else(|| {
                VerificationError::InvalidProofShape(
                    "preprocessed local values should exist".to_string(),
                )
            })?;
        let mut points = vec![(zeta, local)];
        if matrix.point_count == 2 {
            points.push((
                zeta_next,
                opt_opened_preprocessed_next_targets
                    .clone()
                    .ok_or_else(|| {
                        VerificationError::InvalidProofShape(
                            "preprocessed next values should exist".to_string(),
                        )
                    })?,
            ));
        }
        coms_to_verify.push((
            preprocessed_commit.clone().ok_or_else(|| {
                VerificationError::InvalidProofShape("preprocessed commitment missing".to_string())
            })?,
            vec![(trace_domain, points)],
        ));
    }

    // Verify polynomial openings using PCS
    let mmcs_op_ids = pcs.verify_circuit::<WIDTH, RATE, CP>(
        circuit,
        &challenge_targets[3..], // PCS challenges (after alpha, zeta, zeta_next)
        &mut challenger,
        &coms_to_verify,
        opening_proof,
        pcs_params,
    )?;

    // Compute quotient polynomial evaluation from chunks
    let quotient = recompose_quotient_from_chunks_circuit::<
        SC,
        InputProof,
        OpeningProof,
        Comm,
        PcsDomain<SC>,
    >(
        circuit,
        &quotient_chunks_domains,
        opened_quotient_chunks_targets,
        zeta,
        pcs,
    );

    // Evaluate AIR constraints at out-of-domain point
    // Note that lookups are not supported for recursive single STARK verification.
    let sels = pcs.selectors_at_point_circuit(circuit, &init_trace_domain, &zeta);
    // Periodic columns are verifier-recomputed AIR constants, evaluated at the
    // opening point over the same `init_trace_domain` the native verifier uses.
    let periodic_columns = air.periodic_columns();
    let periodic_values = pcs.evaluate_periodic_columns_at_point_circuit(
        circuit,
        &init_trace_domain,
        &periodic_columns,
        zeta,
    )?;
    let columns_targets = ColumnsTargets {
        challenges: &[],
        public_values,
        permutation_local_values: &[],
        permutation_next_values: &[],
        permutation_values: &[],
        local_prep_values: opt_opened_preprocessed_local_targets
            .as_ref()
            .map_or(&[], |p| p),
        next_prep_values: opt_opened_preprocessed_next_targets
            .as_ref()
            .map_or(&[], |p| p),
        periodic_values: &periodic_values,
        local_values: opened_trace_local_targets,
        next_values: opened_trace_next_targets,
    };

    let dummy_lookup_metadata = LookupMetadata { contexts: &[] };
    let folded_constraints = air.eval_folded_circuit(
        circuit,
        &sels,
        &alpha,
        &dummy_lookup_metadata,
        columns_targets,
        &lookup_gadget,
    );

    // Verify: constraints / Z_H(zeta) == quotient(zeta)
    let folded_mul = circuit.mul(folded_constraints, sels.inv_vanishing);
    circuit.connect(folded_mul, quotient);

    Ok(mmcs_op_ids)
}

/// Generate all challenges for STARK verification.
///
/// This includes:
/// - Base STARK challenges (alpha, zeta, zeta_next)
/// - PCS-specific challenges (e.g., FRI betas, query indices)
#[allow(clippy::too_many_arguments)]
fn get_circuit_challenges<
    A: RecursiveAir<Val<SC>, SC::Challenge, LogUpGadget>,
    SC: StarkGenericConfig,
    Comm: Recursive<
            SC::Challenge,
            Input = <SC::Pcs as Pcs<SC::Challenge, SC::Challenger>>::Commitment,
        > + ObservableCommitment,
    InputProof: Recursive<SC::Challenge>,
    OpeningProof: Recursive<SC::Challenge>,
    CP: ChallengerPermConfig,
    const WIDTH: usize,
    const RATE: usize,
>(
    _air: &A,
    config: &SC,
    proof_targets: &ProofTargets<SC, Comm, OpeningProof>,
    public_values: &[Target],
    preprocessed_width: usize,
    quotient_degree: usize,
    preprocessed_commit: &Option<Comm>,
    init_trace_domain: &PcsDomain<SC>,
    layout: &NativeStarkLayout<'_>,
    circuit: &mut CircuitBuilder<SC::Challenge>,
    pcs_params: &PcsVerifierParams<SC, InputProof, OpeningProof, Comm>,
    challenger_perm_config: CP,
) -> Result<(Vec<Target>, CircuitChallenger<WIDTH, RATE, CP>), CircuitBuilderError>
where
    SC::Pcs: RecursivePcs<
            SC,
            InputProof,
            OpeningProof,
            Comm,
            <SC::Pcs as Pcs<SC::Challenge, SC::Challenger>>::Domain,
        >,
    Val<SC>: PrimeField64,
    SC::Challenge: ExtensionField<Val<SC>> + PrimeCharacteristicRing,
{
    let pcs = config.pcs();

    // Compute the trace domain generator for zeta_next = zeta * generator
    // The generator is the primitive n-th root of unity for the init_trace_domain
    let first_point = pcs.first_point(init_trace_domain);
    let next_point = init_trace_domain
        .next_point(first_point)
        .expect("init_trace_domain should have next_point");
    let trace_domain_generator = next_point * first_point.inverse();

    let mut challenger = CircuitChallenger::<WIDTH, RATE, CP>::new(challenger_perm_config);

    // Set up challenge parameters matching native challenger behavior
    let degree_bits = proof_targets.degree_bits;
    let transcript_seed = domain_separator_seed(
        &crate::transcript::uni_stark_shape(
            _air,
            preprocessed_width,
            public_values.len(),
            degree_bits,
            degree_bits - config.is_zk(),
            quotient_degree,
            SC::Pcs::ZK,
            config.ood_proof_of_work_bits(),
        )
        .domain_separator::<Val<SC>, SC::Challenge>(),
    );
    let challenge_params = StarkChallengeParams {
        transcript_seed,
        preprocessed_width,
        preprocessed_commit,
        trace_domain_generator,
        ood_pow_bits: config.ood_proof_of_work_bits(),
    };

    // Allocate base STARK challenges (alpha, zeta, zeta_next) using Fiat-Shamir
    let base_challenges = StarkChallenges::allocate::<SC, Comm, OpeningProof>(
        circuit,
        &mut challenger,
        proof_targets,
        public_values,
        &challenge_params,
    )?;

    let opened_values_no_lookups = OpenedValuesTargetsWithLookups {
        opened_values_no_lookups: proof_targets.opened_values_targets.clone(),
        permutation_local_targets: vec![],
        permutation_next_targets: vec![],
    };

    // Observe opened values before getting PCS challenges, when this PCS's native
    // transcript expects them pre-observed (FRI). WHIR observes them itself,
    // interleaved with its own per-commitment challenges, inside verify_circuit.
    if SC::Pcs::PRE_OBSERVES_OPENED_VALUES {
        // Hiding FRI appends its random openings to each claim before seeding
        // and observing the PCS transcript. Reuse the batch verifier's native
        // ordering for the single-instance layout as well.
        let fri_random_rounds = SC::Pcs::get_fri_random_opened_values(&proof_targets.opening_proof);
        let claims = collect_opened_values_circuit::<SC>(
            core::slice::from_ref(&opened_values_no_lookups),
            fri_random_rounds,
            layout,
        );
        let seed = SC::Pcs::claims_transcript_seed(pcs_params, claimed_evaluation_counts(&claims));
        observe_claims_circuit::<SC, CP, WIDTH, RATE>(circuit, &mut challenger, &seed, &claims);
    }

    // Get PCS-specific challenges (FRI betas, query indices, etc.)
    let pcs_challenges = SC::Pcs::get_challenges_circuit::<WIDTH, RATE, CP>(
        circuit,
        &mut challenger,
        &proof_targets.opening_proof,
        &opened_values_no_lookups,
        pcs_params,
    )?;

    // Return flat vector: [alpha, zeta, zeta_next, ...pcs_challenges] and challenger for PCS verification
    let mut all_challenges = base_challenges.to_vec();
    all_challenges.extend(pcs_challenges);
    Ok((all_challenges, challenger))
}

/// Validate the shape of the proof (dimensions, lengths).
fn validate_proof_shape<A, SC: StarkGenericConfig, Comm>(
    air: &A,
    opened_values: &OpenedValuesTargets<SC>,
    preprocessed_width: usize,
    preprocessed_commit: &Option<Comm>,
    quotient_degree: usize,
) -> Result<(), VerificationError>
where
    A: RecursiveAir<Val<SC>, SC::Challenge, LogUpGadget>,
    SC::Challenge: PrimeCharacteristicRing,
{
    let air_width = A::width(air);

    if preprocessed_commit.is_some() && preprocessed_width == 0 {
        return Err(VerificationError::InvalidProofShape(
            "There is a preprocessed commit but no opening values provided.".to_string(),
        ));
    }

    if preprocessed_commit.is_none() && preprocessed_width > 0 {
        return Err(VerificationError::InvalidProofShape(
            "Preprocessed width is non-zero but no preprocessed commit provided.".to_string(),
        ));
    }

    let OpenedValuesTargets {
        trace_local_targets: opened_trace_local,
        trace_next_targets: opened_trace_next,
        preprocessed_local_targets: opened_prep_local,
        preprocessed_next_targets: opened_prep_next,
        quotient_chunks_targets: opened_quotient_chunks,
        random_targets: opened_random,
        ..
    } = opened_values;

    // The next-row opening is suppressed (empty) for AIRs that do not access it.
    let expected_next_len = if air.opens_trace_next() { air_width } else { 0 };
    if opened_trace_local.len() != air_width || opened_trace_next.len() != expected_next_len {
        return Err(VerificationError::InvalidProofShape(format!(
            "Expected opened_trace_local and opened_trace_next to have length {air_width} and \
             {expected_next_len}, got {} and {}",
            opened_trace_local.len(),
            opened_trace_next.len()
        )));
    }

    let preprocessed_local_len = opened_prep_local.as_ref().map_or(0, |v| v.len());
    let preprocessed_next_len = opened_prep_next.as_ref().map_or(0, |v| v.len());
    let expected_next_len = if air.opens_preprocessed_next() {
        preprocessed_width
    } else {
        0
    };
    if preprocessed_width != preprocessed_local_len || expected_next_len != preprocessed_next_len {
        // Verifier expects preprocessed trace while proof does not have it, or vice versa
        return Err(VerificationError::InvalidProofShape(format!(
            "Expected preprocessed width {preprocessed_width} and next width {expected_next_len} but local has length {preprocessed_local_len} and next has length {preprocessed_next_len}"
        )));
    }

    if opened_quotient_chunks.len() != quotient_degree {
        return Err(VerificationError::InvalidProofShape(format!(
            "Expected opened_quotient_chunks to have length {}, got {}",
            quotient_degree,
            opened_quotient_chunks.len()
        )));
    }

    if opened_quotient_chunks
        .iter()
        .any(|opened_chunk| opened_chunk.len() != SC::Challenge::DIMENSION)
    {
        return Err(VerificationError::InvalidProofShape(format!(
            "Invalid quotient chunk length: expected {}",
            SC::Challenge::DIMENSION
        )));
    }

    if let Some(r_comm) = &opened_random
        && r_comm.len() != SC::Challenge::DIMENSION
    {
        return Err(VerificationError::InvalidProofShape(format!(
            "Expected opened random values to have length {}, got {}",
            SC::Challenge::DIMENSION,
            r_comm.len()
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use p3_circuit::CircuitBuilder;
    use p3_circuit::ops::{Poseidon2Config, generate_poseidon2_trace, generate_recompose_trace};
    use p3_circuit::test_utils::{FibonacciAir, generate_trace_rows};
    use p3_field::PrimeCharacteristicRing;
    use p3_koala_bear::{KoalaBear, default_koalabear_poseidon2_16};
    use p3_poseidon2_circuit_air::KoalaBearD4Width16;
    use p3_test_utils::koala_bear_params::{
        Challenge, DIGEST_ELEMS, F, MyCompress, MyConfig, MyHash, RATE, WIDTH, make_test_config,
        test_fri_scalars,
    };
    use p3_uni_stark::{prove, verify};

    use super::verify_p3_uni_proof_circuit;
    use crate::StarkVerifierInputsBuilder;
    use crate::pcs::fri::{
        FriProofTargets, FriVerifierParams, InputProofTargets, MerkleCapTargets,
        RecExtensionValMmcs, RecValMmcs, Witness,
    };
    use crate::pcs::{restore_fri_query_paths, set_fri_mmcs_private_data};
    use crate::verifier::VerificationError;

    type RecVal = RecValMmcs<F, DIGEST_ELEMS, MyHash, MyCompress>;
    type InnerFri = FriProofTargets<
        F,
        Challenge,
        RecExtensionValMmcs<F, Challenge, DIGEST_ELEMS, RecVal>,
        InputProofTargets<F, Challenge, RecVal>,
        Witness<F>,
    >;

    #[test]
    fn uni_recursive_verifier_rejects_ood_pow_bits_at_or_above_field_bits() {
        let valid_config = make_test_config();
        let air = FibonacciAir {};
        let trace = generate_trace_rows::<KoalaBear>(0, 1, 8);
        let pis = [
            KoalaBear::ZERO,
            KoalaBear::ONE,
            KoalaBear::from_u64(21),
        ];
        let proof = prove(&valid_config, &air, trace, &pis).unwrap();
        verify(&valid_config, &air, &proof, &pis).unwrap();

        let scalars = test_fri_scalars();
        let fri_params = FriVerifierParams::with_mmcs(
            scalars.log_blowup,
            scalars.log_final_poly_len,
            scalars.max_log_arity,
            scalars.commit_pow_bits,
            scalars.query_pow_bits,
            scalars.num_queries,
            Poseidon2Config::KOALA_BEAR_D4_W16,
        );

        for invalid_bits in [31usize, 32, 64, 255] {
            let bad_config = make_test_config().with_ood_proof_of_work_bits(invalid_bits);
            let mut circuit = CircuitBuilder::<Challenge>::new();
            let vi = StarkVerifierInputsBuilder::<
                MyConfig,
                MerkleCapTargets<F, DIGEST_ELEMS>,
                InnerFri,
            >::allocate(&mut circuit, &proof, None, pis.len());
            let res = verify_p3_uni_proof_circuit::<
                FibonacciAir,
                MyConfig,
                MerkleCapTargets<F, DIGEST_ELEMS>,
                InputProofTargets<F, Challenge, RecValMmcs<F, DIGEST_ELEMS, MyHash, MyCompress>>,
                InnerFri,
                Poseidon2Config,
                WIDTH,
                RATE,
            >(
                &bad_config,
                &air,
                &mut circuit,
                &vi.proof_targets,
                &vi.air_public_targets,
                &vi.preprocessed_commit,
                &fri_params,
                Poseidon2Config::KOALA_BEAR_D4_W16,
            );
            assert!(
                matches!(res, Err(VerificationError::InvalidProofShape(_))),
                "expected InvalidProofShape for ood_pow_bits={invalid_bits}, got {res:?}"
            );
        }
    }

    #[test]
    fn uni_recursive_verifier_rejects_nonzero_ood_pow_witness_at_zero_bits() {
        let config = make_test_config();
        let air = FibonacciAir {};
        let trace = generate_trace_rows::<KoalaBear>(0, 1, 8);
        let pis = [
            KoalaBear::ZERO,
            KoalaBear::ONE,
            KoalaBear::from_u64(21),
        ];
        let mut proof = prove(&config, &air, trace, &pis).unwrap();
        verify(&config, &air, &proof, &pis).unwrap();

        let scalars = test_fri_scalars();
        let fri_params = FriVerifierParams::with_mmcs(
            scalars.log_blowup,
            scalars.log_final_poly_len,
            scalars.max_log_arity,
            scalars.commit_pow_bits,
            scalars.query_pow_bits,
            scalars.num_queries,
            Poseidon2Config::KOALA_BEAR_D4_W16,
        );

        let mut circuit = CircuitBuilder::<Challenge>::new();
        circuit.enable_poseidon2_perm::<KoalaBearD4Width16, _>(
            generate_poseidon2_trace::<Challenge, KoalaBearD4Width16>,
            default_koalabear_poseidon2_16(),
        );
        circuit.enable_recompose::<F>(generate_recompose_trace::<F, Challenge>);
        let vi = StarkVerifierInputsBuilder::<
            MyConfig,
            MerkleCapTargets<F, DIGEST_ELEMS>,
            InnerFri,
        >::allocate(&mut circuit, &proof, None, pis.len());
        let op_ids = verify_p3_uni_proof_circuit::<
            FibonacciAir,
            MyConfig,
            MerkleCapTargets<F, DIGEST_ELEMS>,
            InputProofTargets<F, Challenge, RecValMmcs<F, DIGEST_ELEMS, MyHash, MyCompress>>,
            InnerFri,
            Poseidon2Config,
            WIDTH,
            RATE,
        >(
            &config,
            &air,
            &mut circuit,
            &vi.proof_targets,
            &vi.air_public_targets,
            &vi.preprocessed_commit,
            &fri_params,
            Poseidon2Config::KOALA_BEAR_D4_W16,
        )
        .unwrap();

        let compiled = circuit.build().unwrap();
        let transcript =
            crate::generation::replay_uni_stark_transcript(&config, &air, &proof, &pis, None)
                .unwrap();
        let (val_mmcs, native_fri) = p3_test_utils::koala_bear_params::test_fri_instance();
        let mut challenger = transcript.challenger;
        crate::generation::observe_opened_values::<MyConfig>(
            &mut challenger,
            &transcript.commitments_with_opening_points,
            native_fri.batch_proof_of_work_bits,
        );
        let claims: alloc::vec::Vec<_> = transcript
            .commitments_with_opening_points
            .into_iter()
            .map(Into::into)
            .collect();
        let query_paths = restore_fri_query_paths(
            &native_fri,
            &val_mmcs,
            &val_mmcs,
            &proof.opening_proof,
            &mut challenger,
            &claims,
        )
        .unwrap();

        // Honest zero ood_pow_witness passes.
        let (pub_ok, priv_ok) = vi.pack_values(&pis, &proof, &None);
        let mut runner_ok = compiled.runner();
        runner_ok.set_public_inputs(&pub_ok).unwrap();
        runner_ok.set_private_inputs(&priv_ok).unwrap();
        set_fri_mmcs_private_data::<F, Challenge, DIGEST_ELEMS>(
            &mut runner_ok,
            &op_ids,
            &query_paths,
            Poseidon2Config::KOALA_BEAR_D4_W16,
        )
        .unwrap();
        runner_ok.run().expect("canonical zero witness must pass");

        // Non-zero ood_pow_witness at ood_pow_bits = 0 must be rejected (matching native NonCanonicalOodPowWitness).
        proof.ood_pow_witness = KoalaBear::ONE;
        assert!(verify(&config, &air, &proof, &pis).is_err());
        let (pub_bad, priv_bad) = vi.pack_values(&pis, &proof, &None);
        let mut runner_bad = compiled.runner();
        runner_bad.set_public_inputs(&pub_bad).unwrap();
        runner_bad.set_private_inputs(&priv_bad).unwrap();
        set_fri_mmcs_private_data::<F, Challenge, DIGEST_ELEMS>(
            &mut runner_bad,
            &op_ids,
            &query_paths,
            Poseidon2Config::KOALA_BEAR_D4_W16,
        )
        .unwrap();
        assert!(
            matches!(
                runner_bad.run(),
                Err(p3_circuit::CircuitError::WitnessConflict { .. })
            ),
            "recursive verifier must reject non-zero ood_pow_witness at ood_pow_bits = 0"
        );
    }
}
