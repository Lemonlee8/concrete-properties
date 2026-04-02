"""Tests for the NZS3101 class."""

import numpy as np
import pytest
from sectionproperties.pre.library.primitive_sections import rectangular_section

import concreteproperties.stress_strain_profile as ssp
from concreteproperties import (
    ConcreteSection,
    PrestressedSection,
    add_bar_rectangular_array,
)
from concreteproperties.concrete_section import ConcreteSection
from concreteproperties.design_codes import design_code
from concreteproperties.design_codes.gb50010 import GB50010
from concreteproperties.material import Concrete, Steel, SteelBar


def create_dummy_section() -> ConcreteSection:
    """Creates a dummy section.

    Args:
        design_code: Design code to use
        prob_section: Whether or not to use probable strength properties
        section_type: The type of member being analysed

    Returns:
        ConcreteSection object
    """
    # dummy beam section with fixed properties to fulfil design_code.concrete_section
    # checks, not utilised for any section analysis

    mconcrete = GB50010().create_concrete_material(strength_grade="C40")
    bar = GB50010().create_steel_material(bar_type="HRB400")
    strand = GB50010().create_strand_material(
        strand_type="SD15.2", fptk=1860, initial_prestress=1000
    )

    d_sec = 800  # box depth
    b_sec = 500  # box width
    tf_sec = 0  # box thickness
    Ast = 1000
    Asb = 1000

    # strand properties
    strand_area = 140  # area of each strand
    hp = 600  # distance from tendon ducts to the top of the section

    secG = rectangular_section(d=d_sec, b=b_sec, material=mconcrete)
    # # top bar
    geom = add_bar_rectangular_array(
        geometry=secG,
        area=Ast / 3,
        material=bar,
        n_x=3,
        x_s=(b_sec - 100) / 2,
        anchor=(50, d_sec - 40),
    )

    # # add bottom bars
    geom = add_bar_rectangular_array(
        geometry=geom,
        area=Asb / 4,
        material=bar,
        n_x=4,
        x_s=(b_sec - 100) / 3,
        anchor=(50, 50),
    )

    # add strands (6 x 8 strand tendons)
    geom = add_bar_rectangular_array(
        geometry=geom,
        area=8 * strand_area,
        material=strand,
        n_x=1,
        x_s=0.0,
        n_y=1,
        y_s=0.0,
        anchor=(b_sec / 2, d_sec - hp),
    )

    # create prestressed section objects
    mySec = PrestressedSection(geom)

    myCode = GB50010()
    myCode.assign_concrete_section(concrete_section=mySec)

    return myCode.concrete_section


def test_gb50010_ultimate_bending_capacity_beam_no_axial():
    """Tests ultimate bending capacity (pure bending)."""
    bcode = GB50010()
    conc_sec = create_dummy_section()
    bcode.assign_concrete_section(conc_sec)

    ultimate_results = bcode.ultimate_bending_capacity()
    ultimate_results.print_results()
    assert pytest.approx(ultimate_results.m_y / 1e6, rel=0.001) == 0
