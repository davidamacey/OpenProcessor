"""The ZAP row's standing exception and scan scope (gate op-gate34, 6 Dec).

CSP ``style-src 'unsafe-inline'`` (alert 10055) is a written standing exception: Svelte and library markup
set ``style="..."`` attributes, which SvelteKit's ``kit.csp`` hashes do not cover. The third-party test
provider (Dex, ``dex:5556``) is outside the product and is kept out of the scan.
"""

from __future__ import annotations

from scripts.bench import _accounts_judge_ops as jo, _accounts_rows_ops as ro


def test_the_csp_style_exception_stands_without_a_hand_over_file_and_names_its_reason() -> None:
    alerts = jo.zap_alerts(
        {
            'site': [
                {
                    'alerts': [
                        {
                            'pluginid': '10055',
                            'name': 'CSP: style-src unsafe-inline',
                            'riskcode': '2',
                        }
                    ]
                }
            ]
        }
    )
    out = jo.judge_zap(alerts, {}, scans=2)
    assert out['verdict'] == 'pass'
    assert out['measured']['excepted'] == ['10055']
    assert 'unsafe-inline' in jo.STANDING_ZAP_EXCEPTIONS['10055']
    assert jo.judge_zap(alerts, {'10038': 'r'}, scans=2)['measured']['excepted'] == ['10055']


def test_the_zap_scan_leaves_the_third_party_test_provider_alone() -> None:
    options = ro.zap_exclusion_options()
    assert any('dex:5556' in o for o in options)
    assert len({o.split('=')[0] for o in options}) == len(options)  # one list index each
