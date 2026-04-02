"""GB 50010:2010 ver2015 Chinese Concrete Design Code."""

#  todo: to be checked.
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import interp1d

import concreteproperties.results as res
import concreteproperties.stress_strain_profile as ssp
from concreteproperties.design_codes.design_code import DesignCode
from concreteproperties.material import Concrete, SteelBar, SteelStrand
from concreteproperties.post import DEFAULT_UNITS, si_n_mm
from concreteproperties.prestressed_section import PrestressedSection
from concreteproperties.stress_strain_profile import StrandHardening
from concreteproperties.utils import AnalysisError

if TYPE_CHECKING:
    from concreteproperties.concrete_section import ConcreteSection


class GB50010(DesignCode):
    """GB 50010:2010/2015 Chinese Standard for Concrete Design.

    双层本构设计：
    1. 分析层：使用真实的抛物线-矩形本构关系（ConcreteUltimateProfile）
    2. 设计层：简化为等效矩形应力块（用于承载力计算）

    References:
        - GB 50010-2015: Section 6.2.1
        - GB 50010-2015: Section 6.2.6
    """

    # Table 4.1.3 & 4.1.4 GB 50010-2015
    CONCRETE_GRADES = {
        "C15": {"fcuk": 15, "fck": 10.0, "fc": 7.2, "fctk": 1.27, "ft": 0.91},
        "C20": {"fcuk": 20, "fck": 13.4, "fc": 9.6, "fctk": 1.54, "ft": 1.10},
        "C25": {"fcuk": 25, "fck": 16.7, "fc": 11.9, "fctk": 1.78, "ft": 1.27},
        "C30": {"fcuk": 30, "fck": 20.1, "fc": 14.3, "fctk": 2.01, "ft": 1.43},
        "C35": {"fcuk": 35, "fck": 23.4, "fc": 16.7, "fctk": 2.20, "ft": 1.57},
        "C40": {"fcuk": 40, "fck": 26.8, "fc": 19.1, "fctk": 2.39, "ft": 1.71},
        "C45": {"fcuk": 45, "fck": 29.6, "fc": 21.1, "fctk": 2.51, "ft": 1.80},
        "C50": {"fcuk": 50, "fck": 32.4, "fc": 23.1, "fctk": 2.64, "ft": 1.89},
        "C55": {"fcuk": 55, "fck": 35.5, "fc": 25.3, "fctk": 2.74, "ft": 1.96},
        "C60": {"fcuk": 60, "fck": 38.5, "fc": 27.5, "fctk": 2.85, "ft": 2.04},
        "C65": {"fcuk": 65, "fck": 41.5, "fc": 29.7, "fctk": 2.93, "ft": 2.09},
        "C70": {"fcuk": 70, "fck": 44.5, "fc": 31.8, "fctk": 2.99, "ft": 2.14},
        "C75": {"fcuk": 75, "fck": 47.4, "fc": 33.8, "fctk": 3.05, "ft": 2.18},
        "C80": {"fcuk": 80, "fck": 50.2, "fc": 35.9, "fctk": 3.11, "ft": 2.22},
    }

    STEELBAR_GRADES = {
        "HPB300": {"fyk": 300, "fy": 270, "fstk": 420, "delta_gt": 0.10},
        "HRB335": {"fyk": 335, "fy": 300, "fstk": 455, "delta_gt": 0.075},
        "HRB400": {"fyk": 400, "fy": 360, "fstk": 540, "delta_gt": 0.075},
        "HRB500": {"fyk": 500, "fy": 435, "fstk": 630, "delta_gt": 0.075},
    }

    STEELSTRAND_GRADES = {
        "SD15.2": {
            "A": 140,
        },
    }

    # Section 6.2.6 GB 50010
    STRESS_BLOCK_PARAMS = {
        "C15": {"alpha_1": 1.00, "beta_1": 0.80},
        "C20": {"alpha_1": 1.00, "beta_1": 0.80},
        "C25": {"alpha_1": 1.00, "beta_1": 0.80},
        "C30": {"alpha_1": 1.00, "beta_1": 0.80},
        "C35": {"alpha_1": 1.00, "beta_1": 0.80},
        "C40": {"alpha_1": 1.00, "beta_1": 0.80},
        "C45": {"alpha_1": 1.00, "beta_1": 0.80},
        "C50": {"alpha_1": 1.00, "beta_1": 0.80},
        "C55": {"alpha_1": 0.99, "beta_1": 0.79},
        "C60": {"alpha_1": 0.98, "beta_1": 0.78},
        "C65": {"alpha_1": 0.97, "beta_1": 0.77},
        "C70": {"alpha_1": 0.96, "beta_1": 0.76},
        "C75": {"alpha_1": 0.95, "beta_1": 0.75},
        "C80": {"alpha_1": 0.94, "beta_1": 0.74},
    }

    def __init__(self, version: str = "2015") -> None:
        """Initialize GB50010 design code.

        Args:
            version: Code version. Defaults to "2015".
        """
        super().__init__()
        self.version = version

    def assign_concrete_section(
        self,
        concrete_section: ConcreteSection,
    ) -> None:
        """Assigns a concrete section to the design code.

        Args:
            concrete_section: Concrete section object to analyse

        Raises:
            ValueError: If there is meshed reinforcement within the concrete_section
        """
        self.concrete_section = concrete_section

        # check to make sure there are no meshed reinforcement regions
        if self.concrete_section.reinf_geometries_meshed:
            msg = "Meshed reinforcement is not supported in this design code."
            raise ValueError(msg)

        # assign default units if not provided
        if self.concrete_section.default_units is DEFAULT_UNITS:
            self.concrete_section.default_units = si_n_mm
            self.concrete_section.gross_properties.default_units = si_n_mm

        # calculate squash and tensile load
        squash, tensile = self.squash_tensile_load()
        self.squash_load = squash
        self.tensile_load = tensile

    def create_concrete_material(  # pyright: ignore [reportIncompatibleMethodOverride]
        self,
        strength_grade: str = "C40",
        colour: str = "lightgrey",
    ) -> Concrete:
        r"""Creates concrete material per GB 50010.
        Args:
            strength_grade: Concrete grade (C20-C80). Defaults to "C40".
            colour: Material color. Defaults to "lightgrey".
        Raises:
            ValueError: If ``strength_grade`` is not in the list of supported grades.

        Returns:
            Concrete material object
        """
        if strength_grade not in self.CONCRETE_GRADES:
            msg = f"strength_grade must be one of {list(self.CONCRETE_GRADES.keys())}"
            raise ValueError(msg)

        grade_data = self.CONCRETE_GRADES[strength_grade]
        fcuk = grade_data["fcuk"]  # Cube compressive strength
        fck = grade_data["fck"]  # characteristic compressive strength
        fc = grade_data["fc"]  # design compressive strength (fck/γc, with γc=1.4)
        fctk = grade_data["fctk"]  # characteristic tensile strength

        # elastic modulus - section 4.1.5 GB 50010-2010
        elastic_modulus = 10**5 / (2.2 + 34.7 / fcuk)  # MPa -> N/mm²

        # for serviceability analysis
        service_profile = ssp.ConcreteLinearNoTension(
            elastic_modulus=elastic_modulus,
            ultimate_strain=0.0033,
            compressive_strength=fck,  # 使用特征值
        )

        # for ultimate strength analysis - using parabolic-rectangular profile
        ultimate_profile = self._create_parabolic_rectangular_profile(
            fc=fc,
            strength_grade=strength_grade,
        )

        # 弯曲抗拉强度
        flexural_tensile_strength = fctk

        concrete = Concrete(
            name=f"{strength_grade} ",
            density=2.4e-6,
            stress_strain_profile=service_profile,
            ultimate_stress_strain_profile=ultimate_profile,
            flexural_tensile_strength=flexural_tensile_strength,
            colour=colour,
        )
        return concrete

    def _create_parabolic_rectangular_profile(
        self,
        fc: float,
        strength_grade: str,
    ) -> ssp.ConcreteUltimateProfile:
        r"""Creates parabolic-rectangular profile based GB 50010.

        （GB 50010-2015, Section 6.2.1）:
            0 < ε ≤ ε₀:     σ = fc[1-(1-ε/ε₀)n]
            ε₀ < ε ≤ εcu:   σ = fc

        Args:
            fc: compressive plateau strength (MPa)
            strength_grade: Concrete grade for parameter selection

        Returns:
            Ultimate profile object
        """
        # GB 50010 parameter formulas
        fcuk = self.CONCRETE_GRADES[strength_grade]["fcuk"]  # cube strength
        eps_0 = 0.002 + 0.5 * (fcuk - 50) * 10**-5  # peak strain (ε₀)
        eps_cu = 0.0033 - (fcuk - 50) * 10**-5
        if eps_cu > 0.0033:
            eps_cu = 0.0033  # maximum ultimate strain (εcu)

        nn = 2.0 - (fcuk - 50) / 60
        if nn > 2.0:
            nn = 2.0

        # using EurocodeParabolicUltimate
        mSSP = ssp.EurocodeParabolicUltimate(
            compressive_strength=fc,
            compressive_strain=eps_0,
            ultimate_strain=eps_cu,
            n=nn,
            n_points=15,
        )
        return mSSP

    def create_steel_material(  # pyright: ignore [reportIncompatibleMethodOverride]
        self,
        bar_type: str = "HRB400",
        colour: str = "yellow",
    ) -> SteelBar:
        r"""Creates steel material per GB 50010.

        Args:
            bar_type: Steel classification. Defaults to "HRB400".
            colour: Material color. Defaults to "grey".

        Returns:
            Steel bar material object
        """
        if bar_type not in self.STEELBAR_GRADES:
            msg = f"steel_type must be one of {list(self.STEELBAR_GRADES.keys())}"
            raise ValueError(msg)

        fy = self.STEELBAR_GRADES[bar_type]["fy"]

        Es = 2.1e5 if bar_type == "HPB300" else 2.0e5

        frStrain = self.STEELBAR_GRADES[bar_type]["delta_gt"]

        return SteelBar(
            name=f"{bar_type}",
            density=7.85e-6,
            stress_strain_profile=ssp.SteelElasticPlastic(
                yield_strength=fy,
                elastic_modulus=Es,
                fracture_strain=frStrain,
            ),
            colour=colour,
        )

    def create_strand_material(
        self,
        strand_type: str = "SD15.2",
        fptk: float = 1860,
        initial_prestress: float = 1000,
        colour: str = "red",
    ) -> SteelStrand:
        r"""Creates strand material per GB 50010.

        Args:
            strand_type: Strand classification. Defaults to "SD15.2".
            fptk: Tensile strength of the strand (MPa). Defaults to 1860.
            colour: Material color. Defaults to "red".

        Returns:
            Steel bar material object
        """
        if strand_type not in self.STEELSTRAND_GRADES:
            msg = f"strand_type must be one of {list(self.STEELSTRAND_GRADES.keys())}"
            raise ValueError(msg)

        fpy = fptk * 0.709  # yield strength of the strand, per GB 50010-2015

        Es = 195e3

        return SteelStrand(
            name=f"{strand_type}-{fptk:.0f}",
            density=7.85e-6,
            stress_strain_profile=StrandHardening(
                yield_strength=fpy,
                elastic_modulus=Es,
                fracture_strain=0.035,
                breaking_strength=fptk,
            ),
            colour="red",
            prestress_stress=initial_prestress,
        )

    def squash_tensile_load(self) -> tuple[float, float]:
        """Calculate the axial compression and axial tensile bearing capacity of the reinforced concrete section.

        Calculate the material-based design strength (fc, fy).

        Returns:
            Axial compression bearing capacity (always positive) and axial tensile bearing capacity (always negative) (N)
        """
        squash_load = 0
        tensile_load = 0

        # 遍历所有混凝土几何
        for conc_geom in self.concrete_section.concrete_geometries:
            # 计算面积
            area = conc_geom.calculate_area()

            # 获取混凝土设计抗压强度
            fc = conc_geom.material.ultimate_stress_strain_profile.get_compressive_strength()

            # 累加
            squash_load += area * fc

        # 遍历所有钢筋
        for steel_geom in self.concrete_section.reinf_geometries_lumped:
            # 计算面积
            area = steel_geom.calculate_area()

            # 获取钢筋设计屈服强度
            fy = steel_geom.material.stress_strain_profile.get_yield_strength()

            # 累加
            squash_load += area * fy
            tensile_load -= area * fy  # 受拉为负

        return squash_load, tensile_load

    def ultimate_bending_capacity(  # pyright: ignore [reportIncompatibleMethodOverride]
        self,
        theta: float = 0,
        n_design: float = 0,
    ) -> res.UltimateBendingResults:
        r"""根据GB 50010计算正截面抗弯承载力。

        此方法在给定设计轴力N*的情况下，计算截面的设计抗弯承载力Mu。
        计算基于材料的设计强度(fc, fy)，这些强度已经考虑了材料分项系数。

        可以对计算出的弯矩施加一个可选的`moment_reduction_factor` (弯矩折减系数)。
        这在工程实践中可能用到，但不是规范承载力计算的直接要求。

        Args:
            theta: Angle (in radians) the neutral axis makes with the horizontal axis
                (:math:`-\pi \leq \theta \leq \pi`). Defaults to ``0``.
            n_design: disign axial force N*. Defaults to ``0``. Tension is negative, compression is positive.

        Raises:
            AnalysisError: If the design load is greater than the squash load
            AnalysisError: If the design load is greater than the tensile load

        Returns:
            ultimate_bending_capacity
        """
        # 检查设计轴力是否在承载力范围内
        if n_design > self.squash_load:
            msg = f"Axial force N* = {n_design:.3e} N exceed axial compression force Nu,c = {self.squash_load:.3e} N。"
            raise AnalysisError(msg)
        if n_design < self.tensile_load:
            msg = f"Axial force N* = {n_design:.3e} N exceed axial tensile force Nu,t = {self.tensile_load:.3e} N。"
            raise AnalysisError(msg)

        # 基于截面计算设计承载力
        # 该方法使用基于设计强度fc和fy的极限应力-应变曲线
        if isinstance(self.concrete_section, PrestressedSection):
            design_capacity = self.concrete_section.ultimate_bending_capacity(
                n=n_design
            )
        else:
            design_capacity = self.concrete_section.ultimate_bending_capacity(
                theta=theta, n=n_design
            )

        return design_capacity

    # def ultimate_bending_capacity_simplified(
    #     self,
    #     theta: float = 0,
    #     n_design: float = 0,
    # ) -> dict:
    #     """使用等效矩形应力块进行简化承载力计算（手工设计模式）.

    #     按照 GB 50010 Section 7.2 的设计公式：
    #         Mu = α₁·fc·b·β₁·x·(h₀ - β₁·x/2)

    #     其中 x 由平衡条件确定。
    #     """
    #     # 获取等效应力块参数
    #     stress_block = self.get_equivalent_stress_block(
    #         self.concrete_section.concrete_geometries[0].material
    #     )

    #     # 调用库的分析方法，返回等效参数
    #     result = self.concrete_section.ultimate_bending_capacity(
    #         theta=theta, n=n_design
    #     )

    #     # 附加等效参数信息
    #     result.stress_block_alpha_1 = stress_block["alpha_1"]
    #     result.stress_block_beta_1 = stress_block["beta_1"]
    #     result.stress_block_stress = stress_block["stress"]

    #     return result
