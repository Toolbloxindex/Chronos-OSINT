"""Embed the completed local benchmark table, scripts and styles in one HTML file."""
from argparse import ArgumentParser
import base64
from pathlib import Path
import re

WEB = Path(__file__).resolve().parents[1]/'web'


def uri(path, mime):
    body = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{mime};base64,{body}'


def render(folder=WEB):
    html = (folder/'benchmarks.html').read_text()
    css = (folder/'benchmarks.css').read_text()
    script = (folder/'benchmarks.js').read_text()
    data = (folder/'benchmarks.json').read_text()
    counts = (folder/'benchmarks.csv').read_bytes().decode('utf-8')
    if any(re.search(r'</script',x,re.I) for x in (script,counts,data)):
        raise ValueError('Unsafe embedded content.')
    for font in ('manrope','plex'):
        css = css.replace('/fonts/'+font+'.ttf',uri(folder/'fonts'/(font+'.ttf'),'font/ttf'))
    copyright_text = '\n\n'.join(path.read_text() for path in sorted((folder/'fonts').glob('*-OFL.txt')))
    if not copyright_text or '-->' in copyright_text:
        raise ValueError('Check the local font licences.')
    html = html.replace('/mark.svg',uri(folder/'mark.svg','image/svg+xml'))
    html = html.replace('href="/"','href="http://127.0.0.1:8787/"')
    html = html.replace('href="/benchmarks.csv"','href="'+uri(folder/'benchmarks.csv','text/csv')+'"')
    html = html.replace('<link rel="stylesheet" href="/benchmarks.css">',
                        '<style>\n'+css+'\n</style>\n<!--\n'+copyright_text+'\n-->')
    html = html.replace('<script src="/benchmarks.js" defer></script>','')
    # Place scripts at the end so local file viewers need no server.
    bundle = ('<script id="bench-data" type="application/json">'+data+'</script>\n'
              '<script id="bench-csv" type="text/plain">'+counts+'</script>\n'
              '<script>\n'+script+'\n</script>\n')
    html = html.replace('</body>',bundle+'</body>')
    if any(x in html for x in ('src="/','href="/',"url('/")):
        raise ValueError('Unexpected dependency on a server.')
    return html


def public_report(folder=WEB):
    """Public version of the results page. Never link to the visitor's loopback server."""
    project = 'https://github.com/Toolbloxindex/Chronos-OSINT'
    demo = 'https://www.tomdco.com/projects/chronos#demo'
    html = render(folder)
    html = html.replace('href="http://127.0.0.1:8787/">Open analyzer',
                        f'href="{project}/releases/latest">Get Chronos')
    html = html.replace('href="http://127.0.0.1:8787/"', f'href="{project}"')
    html = html.replace('Loading the local results', 'Loading the results')
    html = html.replace('</head>', f"""
  <meta name="description" content="Compare Chronos timestamp estimates using electrical hum and light flicker. Explore clip length, crowd noise and ordinary phone recordings.">
  <meta property="og:title" content="How often can Chronos find a recording time?">
  <meta property="og:description" content="Explore the measurements behind the audio and video searches.">
  <meta property="og:image" content="https://www.tomdco.com/images/Chronos/crowd.png">
  <style>
    .project-links {{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:8px 22px;margin-top:12px;font-size:14px;font-weight:630}}
    @media print {{.project-links {{display:none}}}}
  </style>
</head>""")
    marker = '    </section>\n    <section aria-label="Compare results"'
    links = f"""      <nav class="project-links" aria-label="Chronos">
        <a href="{demo}">Watch the demo</a>
        <a href="{project}/blob/main/REPORT.md">Read the field report</a>
        <a href="{project}">Source on GitHub</a>
      </nav>
"""
    if marker not in html or '127.0.0.1' in html or 'Get Chronos' not in html:
        raise ValueError('Public links need review.')
    return html.replace(marker, links + marker, 1)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--folder',type=Path,default=WEB)
    p.add_argument('--public',action='store_true',help='Use project and release links for web hosting.')
    args = p.parse_args()
    build = public_report if args.public else render
    args.output.write_text(build(args.folder),encoding='utf-8')
