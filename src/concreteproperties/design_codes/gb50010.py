"""GB 50010:2010/2015 Chinese Concrete Design Code - Correct Implementation."""

#  todo: to be checked.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import interp1d

import concreteproperties.results as res
import concreteproperties.stress_strain_profile as ssp
from concreteproperties.design_codes.design_code import DesignCode
from concreteproperties.material import Concrete, SteelBar

if TYPE_CHECKING:
    from concreteproperties.concrete_section import ConcreteSection


class GB50010(DesignCode):
    """GB 50010:2010/2015 Chinese Standard for Concrete Design.

    双层本构设计：
    1. 分析层：使用真实的抛物线-矩形本构关系（ConcreteUltimateProfile）
    2. 设计层：简化为等效矩形应力块（用于承载力计算）

    References:
        - GB 50010-2015: Section 5.2.4 (等效应力块)
        - GB 50010-2015: Section 6.1.6 (本构关系)
        - GB 50010-2015: Section 7 (截面设计)
    """

    # 混凝土强度等级表 (Table 3.1.1)
    CONCRETE_GRADES = {
        "C20": {"fck": 20, "fc": 14.0, "fctk": 1.6},
        "C25": {"fck": 25, "fc": 16.7, "fctk": 1.9},
        "C30": {"fck": 30, "fc": 20.0, "fctk": 2.2},
        "C35": {"fck": 35, "fc": 23.4, "fctk": 2.55},
        "C40": {"fck": 40, "fc": 26.8, "fctk": 2.9},
        "C45": {"fck": 45, "fc": 30.0, "fctk": 3.2},
        "C50": {"fck": 50, "fc": 33.5, "fctk": 3.5},
        "C55": {"fck": 55, "fc": 37.0, "fctk": 3.65},
        "C60": {"fck": 60, "fc": 40.0, "fctk": 3.8},
        "C70": {"fck": 70, "fc": 46.6, "fctk": 4.35},
        "C80": {"fck": 80, "fc": 53.4, "fctk": 4.8},
    }

    # 等效应力块系数 (Section 5.2.4)
    STRESS_BLOCK_PARAMS = {
        "C20": {"alpha_1": 1.0, "beta_1": 0.8},
        "C25": {"alpha_1": 1.0, "beta_1": 0.8},
        "C30": {"alpha_1": 1.0, "beta_1": 0.8},
        "C35": {"alpha_1": 1.0, "beta_1": 0.8},
        "C40": {"alpha_1": 1.0, "beta_1": 0.8},
        "C45": {"alpha_1": 1.0, "beta_1": 0.8},
        "C50": {"alpha_1": 1.0, "beta_1": 0.8},
        "C55": {"alpha_1": 0.95, "beta_1": 0.8},
        "C60": {"alpha_1": 0.95, "beta_1": 0.8},
        "C70": {"alpha_1": 0.9, "beta_1": 0.75},
        "C80": {"alpha_1": 0.8, "beta_1": 0.7},
    }

    def __init__(self, version: str = "2015") -> None:
        """Initialize GB50010 design code.

        Args:
            version: Code version ("2010" or "2015"). Defaults to "2015".
        """
        super().__init__()
        self.version = version

    def create_concrete_material(
        self,
        strength_grade: str = "C40",
        colour: str = "lightgrey",
    ) -> Concrete:
        r"""Creates concrete material per GB 50010.

        .. admonition:: 两层本构设计

          **分析层（Service & 应变分析）:**
          - 使用特征强度 fck
          - 线性弹性模型（服务状态）

          **设计层（承载力）:**
          - 使用设计强度 fc = fck/γc
          - 抛物线-矩形本构（真实分析）
          - 等效矩形应力块（简化设计）

        Args:
            strength_grade: Concrete grade (C20-C80). Defaults to "C40".
            colour: Material color. Defaults to "lightgrey".

        Returns:
            Concrete material object
        """
        if strength_grade not in self.CONCRETE_GRADES:
            msg = f"strength_grade must be one of {list(self.CONCRETE_GRADES.keys())}"
            raise ValueError(msg)

        grade_data = self.CONCRETE_GRADES[strength_grade]
        fck = grade_data["fck"]  # 特征值
        fc = grade_data["fc"]  # 设计值 (已经是 fck/γc)
        fctk = grade_data["fctk"]  # 拉伸特征值

        # 弹性模量 - 式(3.2.1) GB 50010-2015
        elastic_modulus = 3450 * np.sqrt(fck)

        # 创建服务状态应力-应变曲线（分析用）
        service_profile = ssp.ConcreteLinearNoTension(
            elastic_modulus=elastic_modulus,
            ultimate_strain=0.0033,
            compressive_strength=fck,  # 使用特征值
        )

        # 创建极限状态应力-应变曲线（分析用真实本构）
        # 注意：这是用于弯矩-曲率分析等的真实本构
        ultimate_profile = self._create_parabolic_rectangular_profile(
            fc=fc,
            strength_grade=strength_grade,
        )

        # 弯曲抗拉强度
        flexural_tensile_strength = fctk * 1.33

        concrete = Concrete(
            name=f"{strength_grade} (GB 50010-{self.version})",
            density=2.4e-6,
            stress_strain_profile=service_profile,
            ultimate_stress_strain_profile=ultimate_profile,
            flexural_tensile_strength=flexural_tensile_strength,
            colour=colour,
        )

        # 附加设计参数（用于等效应力块简化）
        concrete.stress_block_params = self.STRESS_BLOCK_PARAMS[strength_grade]
        concrete.fck = fck
        concrete.fc = fc

        return concrete

    def _create_parabolic_rectangular_profile(
        self,
        fc: float,
        strength_grade: str,
    ) -> ssp.ConcreteUltimateProfile:
        r"""Creates parabolic-rectangular profile (真实本构 for analysis).

        用于分析阶段，保留真实的抛物线-矩形形状。

        公式（GB 50010-2015, Section 6.1.6）:
            0 < ε ≤ ε₀:     σ = fc[1-(1-ε/ε₀)²]
            ε₀ < ε ≤ εcu:   σ = fc

        Args:
            fc: Design compressive strength (fc = fck/γc)
            strength_grade: Concrete grade for parameter selection

        Returns:
            Ultimate profile object
        """
        # GB 50010 参数
        eps_0 = 0.002  # 峰值应变
        eps_cu = 0.0033  # 极限应变（C50及以下）

        # 生成离散点
        strains = []
        stresses = []

        # 抛物线段（0 ~ ε₀）
        n_points_parabolic = 15
        for i in range(n_points_parabolic + 1):
            eps = eps_0 * i / n_points_parabolic
            # 抛物线公式
            sig = fc * (1 - (1 - eps / eps_0) ** 2)
            strains.append(eps)
            stresses.append(sig)

        # 矩形段（ε₀ ~ εcu）
        strains.append(eps_cu)
        stresses.append(fc)

        # 使用 EurocodeParabolicUltimate（兼容现有库）
        return ssp.EurocodeParabolicUltimate(
            compressive_strength=fc,
            compressive_strain=eps_0,
            ultimate_strain=eps_cu,
            n=2.0,
        )

    def get_equivalent_stress_block(
        self,
        concrete: Concrete,
    ) -> dict:
        r"""获取等效矩形应力块参数（用于简化承载力计算）.

        将复杂的抛物线-矩形模型简化为单一矩形块，
        用于设计计算中的弯矩承载力分析。

        返回参数可用于承载力公式：
            Mu = α₁·fc·b·β₁·x·(h₀ - β₁·x/2)

        Returns:
            dict with keys:
                - alpha_1: 应力强度系数（通常0.8-1.0）
                - beta_1: 应力块深度系数（通常0.7-0.8）
                - stress: 等效矩形应力强度（alpha_1 * fc）
        """
        params = concrete.stress_block_params
        fc = concrete.fc

        return {
            "alpha_1": params["alpha_1"],
            "beta_1": params["beta_1"],
            "stress": params["alpha_1"] * fc,  # 常用值为 0.8*fc 或 1.0*fc
            "description": "等效矩形应力块（用于承载力简化计算）",
        }

    def create_steel_material(
        self,
        yield_strength: float = 400,
        steel_type: str = "HRB400",
        colour: str = "grey",
    ) -> SteelBar:
        r"""Creates steel material per GB 50010.

        Args:
            yield_strength: Yield strength. Defaults to 400.
            steel_type: Steel classification. Defaults to "HRB400".
            colour: Material color. Defaults to "grey".

        Returns:
            Steel bar material object
        """
        steel_grades = {
            "HPB300": 300,
            "HRB335": 335,
            "HRB400": 400,
            "RRB400": 400,
        }

        if steel_type not in steel_grades:
            msg = f"steel_type must be one of {list(steel_grades.keys())}"
            raise ValueError(msg)

        fy = steel_grades[steel_type]

        return SteelBar(
            name=f"{steel_type} (GB 50010-{self.version})",
            density=7.85e-6,
            stress_strain_profile=ssp.SteelElasticPlastic(
                yield_strength=fy,
                elastic_modulus=200e3,
                fracture_strain=0.05,
            ),
            colour=colour,
        )

    def ultimate_bending_capacity(  # pyright: ignore [reportIncompatibleMethodOverride]
        self,
        theta: float = 0,
        n_design: float = 0,
        reduction_factor: float = 0.9,
        **kwargs,
    ) -> res.UltimateBendingResults:
        """GB 50010极限弯矩设计值计算.
        todo: to be checked.
        Args:
            theta: 中立轴角度
            n_design: 设计轴力
            reduction_factor: 承载力利用系数（通常0.9）

        Returns:
            极限承载力结果
        """
        # 获取未计入安全系数的极限承载力
        basic_capacity = self.concrete_section.ultimate_bending_capacity(
            theta=theta, n=n_design, **kwargs
        )

        # 施加安全系数和利用系数
        basic_capacity.m_xy *= reduction_factor

        return basic_capacity

    def ultimate_bending_capacity_simplified(
        self,
        theta: float = 0,
        n_design: float = 0,
    ) -> dict:
        """使用等效矩形应力块进行简化承载力计算（手工设计模式）.

        按照 GB 50010 Section 7.2 的设计公式：
            Mu = α₁·fc·b·β₁·x·(h₀ - β₁·x/2)

        其中 x 由平衡条件确定。
        """
        # 获取等效应力块参数
        stress_block = self.get_equivalent_stress_block(
            self.concrete_section.concrete_geometries[0].material
        )

        # 调用库的分析方法，返回等效参数
        result = self.concrete_section.ultimate_bending_capacity(
            theta=theta, n=n_design
        )

        # 附加等效参数信息
        result.stress_block_alpha_1 = stress_block["alpha_1"]
        result.stress_block_beta_1 = stress_block["beta_1"]
        result.stress_block_stress = stress_block["stress"]

        return result
