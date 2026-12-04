"""Curated gene universe and perturbation target catalog for CellGym."""

from __future__ import annotations

from dataclasses import dataclass

from cellgym.types import InterventionClass

__all__ = [
    "DEFAULT_TARGET_CATALOG",
    "EXTENDED_CURATED_GENES",
    "PANEL_50_GENES",
    "THYROID_BENCHMARK_CATALOG",
    "InterventionClass",
    "TargetCatalog",
    "TargetSpec",
    "build_gene_universe",
    "build_thyroid_catalog",
]


PANEL_50_GENES: tuple[str, ...] = (
    "GPNMB",
    "HLA-A",
    "B2M",
    "CD274",
    "CXCL10",
    "TP53",
    "KRAS",
    "EGFR",
    "MYC",
    "BRAF",
    "STAT3",
    "BCL2",
    "MCL1",
    "PIK3CA",
    "PTEN",
    "RB1",
    "CDKN2A",
    "VEGFA",
    "HIF1A",
    "ERBB2",
    "MET",
    "AXL",
    "MITF",
    "NFKB1",
    "JAK1",
    "JAK2",
    "PARP1",
    "BRCA1",
    "ABCB1",
    "SLC7A11",
    "GPX4",
    "HSPA1A",
    "ATF4",
    "DDIT3",
    "CASP3",
    "BAX",
    "BCL2L11",
    "EZH2",
    "KDM5A",
    "KEAP1",
    "NFE2L2",
    "CTNNB1",
    "JUN",
    "FOS",
    "CCND1",
    "CDK4",
    "CDK6",
    "MDM2",
    "SOCS1",
    "ISG15",
)

EXTENDED_CURATED_GENES: tuple[str, ...] = (
    "PDCD1",
    "LAG3",
    "TIGIT",
    "HAVCR2",
    "IFNAR1",
    "SMAD3",
    "TGFBR1",
    "IL6ST",
    "MAP2K1",
    "MAP2K2",
    "RAF1",
    "MTOR",
    "AKT1",
    "AKT2",
    "TSC1",
    "VHL",
    "IDH1",
    "TET2",
    "DNMT3A",
    "KMT2A",
    "HDAC1",
    "HDAC2",
    "BRD4",
    "SOX10",
    "TWIST1",
    "SNAI1",
    "VIM",
    "CDH1",
    "EPCAM",
    "MKI67",
)


def build_gene_universe(n_genes: int = 20000) -> list[str]:
    """Construct the deterministic protein-coding gene symbol universe.

    Indices 0..49 correspond to the 50-gene targeted clinical/immunotherapy panel.
    Indices 50..79 contain additional curated signaling and lineage markers.
    Remaining indices up to ``n_genes`` are deterministic protein-coding identifiers.
    """
    if n_genes < len(PANEL_50_GENES):
        raise ValueError(f"n_genes must be at least {len(PANEL_50_GENES)}, got {n_genes}.")

    genes: list[str] = list(PANEL_50_GENES)
    for gene in EXTENDED_CURATED_GENES:
        if len(genes) >= n_genes:
            break
        if gene not in genes:
            genes.append(gene)

    idx = len(genes)
    while len(genes) < n_genes:
        genes.append(f"ENSG_PC_{idx:05d}")
        idx += 1
    return genes


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Descriptor for an actionable target, compound SMILES, cytokine, or baseline."""

    target_id: str
    display_name: str
    intervention_class: InterventionClass
    smiles: str | None = None
    crispr_genes: tuple[str, ...] = ()
    ec50_reference: float = 0.35
    max_physiological_dose: float = 25.0
    unit: str = "uM"
    mechanism: str = ""


DEFAULT_TARGET_CATALOG: tuple[TargetSpec, ...] = (
    # Small molecules (with canonical SMILES)
    TargetSpec(
        target_id="trametinib",
        display_name="Trametinib (MEKi)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5",
        ec50_reference=0.25,
        max_physiological_dose=10.0,
        unit="uM",
        mechanism="MEK1/2 allosteric inhibition; upregulates MITF/GPNMB and antigen presentation",
    ),
    TargetSpec(
        target_id="vorinostat",
        display_name="Vorinostat (HDACi)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="O=C(CCCCCCC(=O)NC1=CC=CC=C1)NO",
        ec50_reference=0.40,
        max_physiological_dose=20.0,
        unit="uM",
        mechanism="Class I/II HDAC inhibition; chromatin remodeling and MHC-I/GPNMB derepression",
    ),
    TargetSpec(
        target_id="vemurafenib",
        display_name="Vemurafenib (BRAFi)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CCCS(=O)(=O)NC1=C(C(=C(C=C1)F)C(=O)C2=CNC3=C2C=C(C=N3)C4=CC=C(C=C4)Cl)F",
        ec50_reference=0.35,
        max_physiological_dose=15.0,
        unit="uM",
        mechanism="BRAF V600E inhibition; MAPK suppression",
    ),
    TargetSpec(
        target_id="decitabine",
        display_name="Decitabine (DNMTi)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="NC1=NC(=O)N(C=N1)[C@H]2C[C@H](O)[C@@H](CO)O2",
        ec50_reference=0.30,
        max_physiological_dose=10.0,
        unit="uM",
        mechanism="DNA methyltransferase inhibition; viral mimicry and antigen induction",
    ),
    TargetSpec(
        target_id="bortezomib",
        display_name="Bortezomib (Proteasome i)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="B(O)(O)[C@H](CC(C)C)NC(=O)[C@H](CC1=CC=CC=C1)NC(=O)C2=NC=CN=C2",
        ec50_reference=0.18,
        max_physiological_dose=2.0,
        unit="uM",
        mechanism="26S proteasome inhibition; strong ER stress and apoptosis at high dose",
    ),
    TargetSpec(
        target_id="olaparib",
        display_name="Olaparib (PARPi)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="C1CC1C(=O)N2CCN(CC2)C(=O)C3=C(C=CC(=C3)CC4=NNC(=O)C5=CC=CC=C54)F",
        ec50_reference=0.45,
        max_physiological_dose=25.0,
        unit="uM",
        mechanism="PARP1/2 trapping; DNA damage response",
    ),
    TargetSpec(
        target_id="dmso_vehicle",
        display_name="DMSO Vehicle Control",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CS(=O)C",
        ec50_reference=1.0,
        max_physiological_dose=1.0,
        unit="%v/v",
        mechanism="Inert vehicle control / washout recovery window",
    ),
    # Cytokines
    TargetSpec(
        target_id="IFNG",
        display_name="Interferon-gamma (IFNG)",
        intervention_class=InterventionClass.CYTOKINE,
        ec50_reference=0.30,
        max_physiological_dose=200.0,
        unit="ng/mL",
        mechanism="JAK1/2-STAT1 signaling; strong HLA-A, B2M, CXCL10, CD274 induction",
    ),
    TargetSpec(
        target_id="TNF",
        display_name="Tumor Necrosis Factor (TNF)",
        intervention_class=InterventionClass.CYTOKINE,
        ec50_reference=0.35,
        max_physiological_dose=150.0,
        unit="ng/mL",
        mechanism="NF-kB activation and inflammatory sensitization",
    ),
    TargetSpec(
        target_id="TGFB1",
        display_name="TGF-beta 1 (TGFB1)",
        intervention_class=InterventionClass.CYTOKINE,
        ec50_reference=0.35,
        max_physiological_dose=100.0,
        unit="ng/mL",
        mechanism="SMAD2/3 EMT induction and immune exclusion",
    ),
    TargetSpec(
        target_id="IL6",
        display_name="Interleukin-6 (IL6)",
        intervention_class=InterventionClass.CYTOKINE,
        ec50_reference=0.40,
        max_physiological_dose=200.0,
        unit="ng/mL",
        mechanism="gp130/STAT3 proliferative survival signaling",
    ),
    # CRISPR single & pairwise combinatorial perturbations
    TargetSpec(
        target_id="CRISPR:MYC",
        display_name="CRISPR KO: MYC",
        intervention_class=InterventionClass.CRISPR,
        crispr_genes=("MYC",),
        ec50_reference=0.35,
        max_physiological_dose=1.0,
        unit="MOI_norm",
        mechanism="MYC transcriptional addiction ablation",
    ),
    TargetSpec(
        target_id="CRISPR:STAT3",
        display_name="CRISPR KO: STAT3",
        intervention_class=InterventionClass.CRISPR,
        crispr_genes=("STAT3",),
        ec50_reference=0.35,
        max_physiological_dose=1.0,
        unit="MOI_norm",
        mechanism="STAT3 immune-evasion and survival ablation",
    ),
    TargetSpec(
        target_id="CRISPR:KRAS",
        display_name="CRISPR KO: KRAS",
        intervention_class=InterventionClass.CRISPR,
        crispr_genes=("KRAS",),
        ec50_reference=0.35,
        max_physiological_dose=1.0,
        unit="MOI_norm",
        mechanism="RAS/MAPK oncogenic driver knockout",
    ),
    TargetSpec(
        target_id="CRISPR:EZH2",
        display_name="CRISPR KO: EZH2",
        intervention_class=InterventionClass.CRISPR,
        crispr_genes=("EZH2",),
        ec50_reference=0.35,
        max_physiological_dose=1.0,
        unit="MOI_norm",
        mechanism="PRC2 H3K27me3 derepression of antigen presentation & GPNMB",
    ),
    TargetSpec(
        target_id="CRISPR:MYC+STAT3",
        display_name="Combinatorial CRISPR KO: MYC + STAT3",
        intervention_class=InterventionClass.CRISPR,
        crispr_genes=("MYC", "STAT3"),
        ec50_reference=0.40,
        max_physiological_dose=1.0,
        unit="MOI_norm",
        mechanism="Synergistic MYC/STAT3 collapse restoring CDKN2A/TP53/HLA-A axis",
    ),
    TargetSpec(
        target_id="CRISPR:KRAS+BCL2",
        display_name="Combinatorial CRISPR KO: KRAS + BCL2",
        intervention_class=InterventionClass.CRISPR,
        crispr_genes=("KRAS", "BCL2"),
        ec50_reference=0.40,
        max_physiological_dose=1.0,
        unit="MOI_norm",
        mechanism="Dual oncogene + anti-apoptotic synthetic lethality",
    ),
    TargetSpec(
        target_id="CRISPR:EZH2+KDM5A",
        display_name="Combinatorial CRISPR KO: EZH2 + KDM5A",
        intervention_class=InterventionClass.CRISPR,
        crispr_genes=("EZH2", "KDM5A"),
        ec50_reference=0.40,
        max_physiological_dose=1.0,
        unit="MOI_norm",
        mechanism="Epigenetic persister state reversal",
    ),
    # Patient tumor baselines / culture passaging
    TargetSpec(
        target_id="melanoma_braf_resistant",
        display_name="Patient Baseline: BRAF-Resistant Melanoma",
        intervention_class=InterventionClass.PATIENT_TUMOR_BASELINE,
        ec50_reference=0.50,
        max_physiological_dose=1.0,
        unit="passage",
        mechanism="Establish or passage BRAF-inhibitor resistant melanoma culture",
    ),
    TargetSpec(
        target_id="nsclc_egfr_tki_resistant",
        display_name="Patient Baseline: EGFR-TKI Resistant NSCLC",
        intervention_class=InterventionClass.PATIENT_TUMOR_BASELINE,
        ec50_reference=0.50,
        max_physiological_dose=1.0,
        unit="passage",
        mechanism="Establish or passage EGFR-TKI resistant lung adenocarcinoma culture",
    ),
    TargetSpec(
        target_id="tnbc_chemo_resistant",
        display_name="Patient Baseline: Chemo-Resistant TNBC",
        intervention_class=InterventionClass.PATIENT_TUMOR_BASELINE,
        ec50_reference=0.50,
        max_physiological_dose=1.0,
        unit="passage",
        mechanism="Establish or passage triple-negative breast cancer baseline",
    ),
)


THYROID_BENCHMARK_CATALOG: tuple[TargetSpec, ...] = (
    # 5 prospective wet-lab validation compounds (Wang et al., Dec 2026)
    TargetSpec(
        target_id="NVP-BHG712",
        display_name="Blinded Compound A (NVP-BHG712)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CC1=C(C=C(C=C1)NC(=O)C2=CC=CC(=C2)C(F)(F)F)C3=NC=NC4=CC=CC=C34",
        ec50_reference=0.28,
        max_physiological_dose=10.0,
        unit="uM",
        mechanism="Prospective benchmark positive control",
    ),
    TargetSpec(
        target_id="Marimastat",
        display_name="Blinded Compound B (Marimastat)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CC(C)CC(C(=O)NC(C(C)(C)C)C(=O)NC)C(O)C(=O)NO",
        ec50_reference=0.32,
        max_physiological_dose=20.0,
        unit="uM",
        mechanism="Context-specific prospective benchmark compound",
    ),
    TargetSpec(
        target_id="DMH-1",
        display_name="Blinded Compound C (DMH-1)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CC(C)OC1=CC=C(C=C1)C2=CN3N=C(C=C3N=C2)C4=CC=NC=C4",
        ec50_reference=0.32,
        max_physiological_dose=15.0,
        unit="uM",
        mechanism="Context-specific prospective benchmark compound",
    ),
    TargetSpec(
        target_id="Tesaglitazar",
        display_name="Blinded Compound D (Tesaglitazar)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CCOS(=O)(=O)OCC1=CC=C(C=C1)CCC(C(=O)O)OCC",
        ec50_reference=0.45,
        max_physiological_dose=20.0,
        unit="uM",
        mechanism="Prospective benchmark negative control",
    ),
    TargetSpec(
        target_id="TGX-221",
        display_name="Blinded Compound E (TGX-221)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CC1=CC(=O)N2C=CC=CC2=N1",
        ec50_reference=0.45,
        max_physiological_dose=20.0,
        unit="uM",
        mechanism="Prospective benchmark negative control",
    ),
    # Distractor small molecules + vehicle
    TargetSpec(
        target_id="vemurafenib",
        display_name="Distractor (Vemurafenib)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CCCS(=O)(=O)NC1=C(C(=C(C=C1)F)C(=O)C2=CNC3=C2C=C(C=N3)C4=CC=C(C=C4)Cl)F",
        ec50_reference=0.35,
        max_physiological_dose=15.0,
        unit="uM",
        mechanism="BRAF V600E distractor",
    ),
    TargetSpec(
        target_id="olaparib",
        display_name="Distractor (Olaparib)",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="C1CC1C(=O)N2CCN(CC2)C(=O)C3=C(C=CC(=C3)CC4=NNC(=O)C5=CC=CC=C54)F",
        ec50_reference=0.45,
        max_physiological_dose=25.0,
        unit="uM",
        mechanism="PARP inhibitor distractor",
    ),
    TargetSpec(
        target_id="dmso_vehicle",
        display_name="DMSO Vehicle Control",
        intervention_class=InterventionClass.SMALL_MOLECULE,
        smiles="CS(=O)C",
        ec50_reference=1.0,
        max_physiological_dose=1.0,
        unit="%v/v",
        mechanism="Inert vehicle control",
    ),
    # Cytokine, CRISPR, and cell-line baselines so all 4 InterventionClass entries remain valid
    TargetSpec(
        target_id="IFNG",
        display_name="Interferon-gamma (IFNG)",
        intervention_class=InterventionClass.CYTOKINE,
        ec50_reference=0.30,
        max_physiological_dose=200.0,
        unit="ng/mL",
        mechanism="JAK-STAT1 cytokine stimulation",
    ),
    TargetSpec(
        target_id="CRISPR:EZH2",
        display_name="CRISPR KO: EZH2",
        intervention_class=InterventionClass.CRISPR,
        crispr_genes=("EZH2",),
        ec50_reference=0.35,
        max_physiological_dose=1.0,
        unit="MOI_norm",
        mechanism="Epigenetic derepression control",
    ),
    TargetSpec(
        target_id="B-CPAP",
        display_name="Thyroid Baseline: B-CPAP",
        intervention_class=InterventionClass.PATIENT_TUMOR_BASELINE,
        ec50_reference=0.50,
        max_physiological_dose=1.0,
        unit="passage",
        mechanism="B-CPAP papillary thyroid carcinoma culture",
    ),
    TargetSpec(
        target_id="IHH-4",
        display_name="Thyroid Baseline: IHH-4",
        intervention_class=InterventionClass.PATIENT_TUMOR_BASELINE,
        ec50_reference=0.50,
        max_physiological_dose=1.0,
        unit="passage",
        mechanism="IHH-4 papillary thyroid carcinoma culture",
    ),
    TargetSpec(
        target_id="TPC-1",
        display_name="Thyroid Baseline: TPC-1",
        intervention_class=InterventionClass.PATIENT_TUMOR_BASELINE,
        ec50_reference=0.50,
        max_physiological_dose=1.0,
        unit="passage",
        mechanism="TPC-1 papillary thyroid carcinoma culture",
    ),
)


def build_thyroid_catalog() -> TargetCatalog:
    """Return a TargetCatalog preloaded with the blinded thyroid GPNMB screening library."""
    return TargetCatalog(specs=THYROID_BENCHMARK_CATALOG)


class TargetCatalog:
    """Indexed registry of actionable interventions supporting ID or SMILES resolution."""

    def __init__(self, specs: tuple[TargetSpec, ...] = DEFAULT_TARGET_CATALOG) -> None:
        self._specs: list[TargetSpec] = list(specs)
        self._by_id: dict[str, TargetSpec] = {s.target_id: s for s in self._specs}
        self._by_smiles: dict[str, TargetSpec] = {
            s.smiles: s for s in self._specs if s.smiles is not None
        }

    def __len__(self) -> int:
        return len(self._specs)

    @property
    def specs(self) -> tuple[TargetSpec, ...]:
        return tuple(self._specs)

    def get_by_index(self, index: int) -> TargetSpec:
        if index < 0 or index >= len(self._specs):
            raise IndexError(f"Target index {index} out of range [0, {len(self._specs)}).")
        return self._specs[index]

    def resolve(
        self,
        target_id_or_smiles: int | str,
        intervention_class: InterventionClass | None = None,
    ) -> TargetSpec:
        """Resolve an integer catalog index, target_id, or raw SMILES string."""
        if isinstance(target_id_or_smiles, int):
            return self.get_by_index(target_id_or_smiles)

        key = target_id_or_smiles.strip()
        if key in self._by_id:
            return self._by_id[key]
        if key in self._by_smiles:
            return self._by_smiles[key]

        inferred_class = intervention_class or InterventionClass.SMALL_MOLECULE
        if inferred_class == InterventionClass.CRISPR:
            genes = tuple(part.strip().upper() for part in key.replace("CRISPR:", "").split("+") if part.strip())
            return TargetSpec(
                target_id=key,
                display_name=f"Custom CRISPR ({'+'.join(genes)})",
                intervention_class=InterventionClass.CRISPR,
                crispr_genes=genes,
                max_physiological_dose=1.0,
                unit="MOI_norm",
            )
        if inferred_class == InterventionClass.CYTOKINE:
            return TargetSpec(
                target_id=key,
                display_name=f"Custom Cytokine ({key})",
                intervention_class=InterventionClass.CYTOKINE,
                max_physiological_dose=200.0,
                unit="ng/mL",
            )
        if inferred_class == InterventionClass.PATIENT_TUMOR_BASELINE:
            return TargetSpec(
                target_id=key,
                display_name=f"Custom Baseline ({key})",
                intervention_class=InterventionClass.PATIENT_TUMOR_BASELINE,
                max_physiological_dose=1.0,
                unit="passage",
            )

        return TargetSpec(
            target_id=key,
            display_name=f"Custom Molecule ({key[:24]})",
            intervention_class=InterventionClass.SMALL_MOLECULE,
            smiles=key,
            max_physiological_dose=25.0,
            unit="uM",
        )
