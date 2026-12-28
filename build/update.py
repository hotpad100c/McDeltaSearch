import os, re, sys, json, base64, hashlib, subprocess, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parse import build_corpus
from path_category import doc_cat

ROOT = os.path.dirname(HERE)
SITE = os.path.join(ROOT, 'site')
WIN = 440
CH = 8 * 1024 * 1024


def windows(d):
    body = '\n'.join((h + '：' if h else '') + t for h, t in d['parts'])
    chunks = [body[k:k + WIN] for k in range(0, max(len(body), 1), WIN - 40)][:3]
    if len(chunks) > 1 and len(chunks[-1]) < 120:
        chunks = chunks[:-1]
    return [d['title'] + '\n' + ch for ch in chunks]


def digest(title, parts):
    return hashlib.sha1(json.dumps([title, parts], ensure_ascii=False).encode()).hexdigest()


def load_site():
    data = json.load(open(f'{SITE}/docs.json', encoding='utf-8'))
    man = json.load(open(f'{SITE}/blobs.json'))
    raw = base64.b64decode(''.join(open(f'{SITE}/{p}').read() for p in man['vectors']['parts']))
    n = data['nwin']
    scale = np.frombuffer(raw, np.float32, n)
    off = 4 * n
    owner = np.frombuffer(raw, np.uint16, n, off)
    off += 2 * n + (2 * n) % 4
    q = np.frombuffer(raw, np.int8, n * 512, off).reshape(n, 512)
    rows = {}
    for i, d in enumerate(data['docs']):
        key = data['versions'][d[0]][2] + '#' + d[2]
        rows[(key, digest(d[1], d[3]))] = [(scale[r], q[r]) for r in np.where(owner == i)[0]]
    return data, man, rows


def write_vectors(scale, q, owner, man):
    n = len(q)
    raw = scale.astype(np.float32).tobytes() + owner.astype(np.uint16).tobytes()
    if (2 * n) % 4:
        raw += b'\0\0'
    raw += q.astype(np.int8).tobytes()
    s = base64.b64encode(raw).decode()
    for p in man['vectors']['parts']:
        os.remove(f'{SITE}/{p}')
    parts = []
    for i in range(0, len(s), CH):
        fn = f'vectors.{i // CH}.txt'
        open(f'{SITE}/{fn}', 'w').write(s[i:i + CH])
        parts.append(fn)
    man['vectors'] = {'parts': parts, 'chars': len(s)}
    json.dump(man, open(f'{SITE}/blobs.json', 'w'))


def update_readme(repo, c):
    path = os.path.join(ROOT, 'README.md')
    text = open(path, encoding='utf-8').read()
    first, last = c['versions'][0]['version'], c['versions'][-1]['version']
    date = subprocess.run(['git', '-C', repo, 'log', '-1', '--format=%cd', '--date=short'],
                          capture_output=True, text=True, check=True).stdout.strip()
    text = re.sub(r'Minecraft \S+ → \S+ 的全部版本变更分析（\d+ 个版本，\d+ 条变更）',
                  f'Minecraft {first} → {last} 的全部版本变更分析（{len(c["versions"])} 个版本，{len(c["docs"])} 条变更）', text)
    text = re.sub(r'数据对应 mcdelta 提交 `[0-9a-f]+`（[\d-]+）',
                  f'数据对应 mcdelta 提交 `{c["commit"][:7]}`（{date}）', text)
    open(path, 'w', encoding='utf-8').write(text)


def main():
    repo = os.environ.get('MCDELTA_REPO', '/root/mcdelta')
    c = build_corpus(repo)
    old, man, old_rows = load_site()
    if old['commit'] == c['commit'] and '--force' not in sys.argv:
        print('already at', c['commit'])
        return

    scale, q, owner, todo = [], [], [], []
    for i, d in enumerate(c['docs']):
        key = c['versions'][d['v']]['version'] + '#' + d['slug']
        rows = old_rows.get((key, digest(d['title'], d['parts'])))
        if rows:
            for s, v in rows:
                scale.append(s); q.append(v); owner.append(i)
        else:
            for t in windows(d):
                todo.append((len(q), t)); scale.append(None); q.append(None); owner.append(i)
    print(f'{old["commit"][:7]} -> {c["commit"][:7]}: {len(c["versions"])} versions, {len(c["docs"])} sections, '
          f'{len(q)} windows, {len(todo)} to embed', flush=True)

    if todo:
        from emb import embed
        todo.sort(key=lambda x: len(x[1]))
        for b in range(0, len(todo), 16):
            batch = todo[b:b + 16]
            for (slot, _), v in zip(batch, embed([t for _, t in batch])):
                s = np.abs(v).max() / 127.0
                scale[slot] = np.float32(s); q[slot] = np.round(v / s).astype(np.int8)

    write_vectors(np.array(scale, np.float32), np.vstack(q), np.array(owner), man)
    data = {
        'commit': c['commit'], 'nwin': len(q),
        'versions': [[v['release'], v['file'], v['version'], v['label'], v['n']] for v in c['versions']],
        'docs': [[d['v'], d['title'], d['slug'], d['parts'], d['classes'], d['form'], d['rank'], doc_cat(d['paths'], 'majority')]
                 for d in c['docs']],
    }
    json.dump(data, open(f'{SITE}/docs.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    update_readme(repo, c)


if __name__ == '__main__':
    main()
