"""Run with Python + Playwright and Chrome. Pass a preview URL or use the offline build."""
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[2]

# Tap the two actual outputs without replacing their connections to the speakers.
METERS = """
const connect = AudioNode.prototype.connect;
window.buses = [];
AudioNode.prototype.connect = function(target, ...args) {
    if (target === this.context.destination) {
        const meter = this.context.createAnalyser();
        meter.fftSize = 16384;
        connect.call(this, meter);
        buses.push({node: this, meter});
    }
    return connect.call(this, target, ...args);
};
window.peakLevels = () => [buses[0], buses.at(-1)].map(({node,meter}) => {
    const data = new Float32Array(meter.fftSize);
    meter.getFloatTimeDomainData(data);
    return [node.gain.value, data.reduce((v,s) => Math.max(v, Math.abs(s)), 0)];
});
"""


def check(page, url):
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.add_init_script(METERS)
    page.set_default_timeout(6000)
    page.goto(url, wait_until='networkidle')
    if page.locator('#audioFile').count():
        page.locator('#audioFile').set_input_files(ROOT / 'ChartForge-Example/Orbit-Rush.mp3')
    page.wait_for_selector('#play:enabled')
    page.click('#settings')
    music = page.get_by_role('slider', name='音乐音量')
    hits = page.get_by_role('slider', name='打击音量')
    assert (music.input_value(), hits.input_value()) == ('80', '43')

    def levels(m, h):
        page.wait_for_timeout(510)
        result = page.evaluate('peakLevels()')
        for (gain, peak), expected in zip(result, (m, h)):
            assert abs(gain - expected / 100) < 1e-5, result
            assert peak > .001 if expected else peak == 0, result
        print(m, h, 'peaks', [round(r[1], 5) for r in result], flush=True)

    music.fill('0')
    hits.fill('70')
    page.click('#play')
    levels(0, 70)
    music.fill('65')
    levels(65, 70)
    hits.fill('0')
    levels(65, 0)
    music.fill('0')
    levels(0, 0)
    hits.fill('63')
    music.fill('44')
    page.click('#ticks')
    assert '已静音' in page.inner_text('#hitVolOut')
    levels(44, 0)
    page.click('#ticks')
    levels(44, 63)
    assert page.evaluate('buses.length') == 2, 'A volume change restarted playback'
    page.click('#play')
    page.click('#rewind')
    page.click('#play')
    levels(44, 63)
    page.click('#play')
    page.click('#ticks')
    page.click('#resetView')
    assert page.inner_text('#volumeOut') == '80%'
    assert page.inner_text('#hitVolOut') == '43%'
    page.click('#rewind')
    page.click('#play')
    levels(80, 43)
    page.click('#play')
    # Browser demo's first playable note is D at 187 ms. The optional
    # Python-generated MCP example has a different sequence.
    if not page.locator('#audioFile').count():
        music.fill('0')
        page.click('#hideOptions')
        page.click('#rewind')
        page.click('#practice')
        page.click('#play')
        page.wait_for_function("() => Number(document.getElementById('seek').value) >= .15")
        page.keyboard.press('d')
        page.wait_for_timeout(65)
        manual = page.evaluate('peakLevels()')
        assert manual[0][1] == 0 and manual[1][1] > .001, manual
        assert page.inner_text('#comboValue') == '1'
        page.evaluate("""() => {
            for (const id of ['volume', 'hitVol']) {
                const slider = document.getElementById(id);
                slider.value = 32;
                slider.dispatchEvent(new Event('input'));
            }
            document.getElementById('ticks').click();
        }""")
        assert page.inner_text('#comboValue') == '1'
        print('manual hit with music muted, combo preserved', manual)
    assert not errors, errors


if __name__ == '__main__':
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        for url in sys.argv[1:] or [(ROOT / '邦多利谱面生成器.html').as_uri()]:
            page = browser.new_page(viewport={'width': 1380, 'height': 920})
            if url.startswith('file:'):
                page.context.set_offline(True)
            print(url, flush=True)
            check(page, url)
            page.close()
        browser.close()
