"""Converters of scripts/research/video/mot_sets.py: UA-DETRAC XML, CityFlow, MOT17, and the converted layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.research.video import mot_sets as ms


if TYPE_CHECKING:
    from pathlib import Path

_XML = """<sequence name="MVI_1">
  <sequence_attribute camera_state="unstable" sence_weather="sunny"/>
  <ignored_region><box left="0" top="0" width="100" height="50"/></ignored_region>
  <frame density="2" num="1"><target_list>
    <target id="7"><box left="10" top="60" width="30" height="20"/>
      <attribute orientation="1" speed="2" trajectory_length="3" truncation_ratio="0" vehicle_type="bus"/></target>
  </target_list></frame>
  <frame density="1" num="2"><target_list>
    <target id="7"><box left="12" top="61" width="30" height="20"/>
      <attribute vehicle_type="bus"/></target>
  </target_list></frame>
</sequence>"""


def test_ua_detrac_xml_gives_boxes_classes_and_ignore_regions(tmp_path: Path) -> None:
    xml = tmp_path / 'MVI_1.xml'
    xml.write_text(_XML)
    seq = ms.ua_detrac_sequence(xml)
    assert (seq.name, seq.frames, seq.width, seq.height) == ('MVI_1', 2, 960, 540)
    assert seq.truth[0] == ms.Row(1, 7, 10.0, 60.0, 30.0, 20.0, 'bus')
    assert seq.ignore == (ms.Region(ms.ALL_FRAMES, 0.0, 0.0, 100.0, 50.0),)


def test_ua_detrac_target_without_attribute_is_refused(tmp_path: Path) -> None:
    xml = tmp_path / 'x.xml'
    xml.write_text(_XML.replace('<attribute vehicle_type="bus"/>', ''))
    with pytest.raises(ValueError, match='without box or attribute'):
        ms.ua_detrac_sequence(xml)


def test_mot17_keeps_pedestrians_and_turns_distractors_into_ignore_boxes(tmp_path: Path) -> None:
    gt = tmp_path / 'gt.txt'
    gt.write_text('1,1,10,10,5,5,1,1,1\n1,2,20,20,5,5,1,7,1\n1,3,30,30,5,5,0,1,1\n')
    seq = ms.mot17_sequence(gt, name='MOT17-02', frames=600, width=1920, height=1080)
    assert [r.track for r in seq.truth] == [1]
    assert seq.ignore == (ms.Region(1, 20.0, 20.0, 5.0, 5.0),)


def test_cityflow_rows_are_vehicles_and_short_lines_are_refused(tmp_path: Path) -> None:
    gt = tmp_path / 'gt.txt'
    gt.write_text('3,9,1,2,3,4,1,-1,-1,-1\n')
    seq = ms.cityflow_camera(gt, name='S01_c001', width=1920, height=1080)
    assert seq.frames == 3
    assert seq.truth[0].cls == 'vehicle'
    gt.write_text('3,9,1\n')
    with pytest.raises(ValueError, match='columns'):
        ms.cityflow_camera(gt, name='S01_c001', width=1, height=1)


def test_written_layout_reads_back_equal(tmp_path: Path) -> None:
    xml = tmp_path / 'MVI_1.xml'
    xml.write_text(_XML)
    seq = ms.ua_detrac_sequence(xml)
    ms.write_sequence(seq, tmp_path / 'out')
    assert ms.read_set(tmp_path / 'out') == [seq]


def test_sequence_name_must_be_a_plain_file_name(tmp_path: Path) -> None:
    gt = tmp_path / 'gt.txt'
    gt.write_text('1,1,1,1,1,1\n')
    with pytest.raises(ValueError, match='plain file name'):
        ms.cityflow_camera(gt, name='../x', width=1, height=1)


def test_hypothesis_class_column_is_optional_and_minus_one_means_none(tmp_path: Path) -> None:
    f = tmp_path / 'h.txt'
    f.write_text('1,4,1,2,3,4,0.9,car\n2,4,1,2,3,4,0.9,-1\n3,4,1,2,3,4\n')
    assert [r.cls for r in ms.read_hypothesis(f)] == ['car', '', '']


def test_an_empty_set_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='no converted sequence'):
        ms.read_set(tmp_path)
