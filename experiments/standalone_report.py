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


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--folder',type=Path,default=WEB)
    args = p.parse_args()
    args.output.write_text(render(args.folder),encoding='utf-8')
