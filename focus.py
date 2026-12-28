"""Deterministic educational blur detector. Pixel grids use floats in [0, 1]."""
import argparse
import json
import math
import random
from pathlib import Path

LAPLACE = ((0, 1, 0), (1, -4, 1), (0, 1, 0))
GAUSSIAN = ((1/16, 2/16, 1/16), (2/16, 4/16, 2/16), (1/16, 2/16, 1/16))
SOBEL_X = ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))
SOBEL_Y = ((-1, -2, -1), (0, 0, 0), (1, 2, 1))


def dimensions(grid):
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("expected a nonempty rectangular grid")
    return len(grid), len(grid[0])


def correlate(grid, kernel, padding="valid", stride=1):
    """CNN-style cross correlation; same padding uses edge replication."""
    h, w = dimensions(grid)
    kh, kw = dimensions(kernel)
    if stride < 1 or kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("positive stride and odd kernel required")
    if padding not in ("valid", "same"):
        raise ValueError("padding must be valid or same")
    ph, pw = kh//2, kw//2
    ys = range(ph, h-ph, stride) if padding == "valid" else range(0,h,stride)
    xs = range(pw, w-pw, stride) if padding == "valid" else range(0,w,stride)
    if not ys or not xs:
        raise ValueError("kernel exceeds input")
    return [[sum(grid[min(h-1,max(0,y+i-ph))][min(w-1,max(0,x+j-pw))] * weight
                 for i,row in enumerate(kernel) for j,weight in enumerate(row))
             for x in xs] for y in ys]


def grayscale(rgb):
    return [[0.2126*r + 0.7152*g + 0.0722*b for r,g,b in row] for row in rgb]


def blur(grid, passes=1):
    for _ in range(passes):
        grid = correlate(grid, GAUSSIAN, "same")
    return grid


def energy(grid):
    return sum(x*x for row in grid for x in row) / (len(grid)*len(grid[0]))


def scores(grid):
    raw = energy(correlate(grid, LAPLACE))
    smooth = blur(grid)
    # Gradient energy ratio: normalized high-frequency response after denoising.
    gx = energy(correlate(smooth, SOBEL_X))
    gy = energy(correlate(smooth, SOBEL_Y))
    lap = energy(correlate(smooth, LAPLACE))
    return {"raw_laplacian": raw, "normalized": lap / max(gx+gy, 1e-12)}


def synthetic_pairs(seed, n, stress=False):
    """Independent base images by split; each base makes a sharp/blurred pair."""
    rng = random.Random(seed)
    for i in range(n):
        side = 24
        background = rng.uniform(.52,.85)
        contrast = rng.uniform(.08,.63) if stress else rng.uniform(.25,.60)
        foreground = max(.01, background-contrast)
        grid = [[background]*side for _ in range(side)]
        x0, y0 = rng.randint(3,5), rng.randint(3,5)
        # Abstract label bars and a rectangle (no real logos or barcodes).
        for x in range(x0,side-4):
            if rng.random() < .55:
                length = rng.randint(9,13)
                for y in range(y0, y0+length):
                    grid[y][x] = foreground
        for y in range(19,21):
            for x in range(5,19):
                grid[y][x] = foreground
        for is_blur in (False, True):
            image = blur(grid, rng.randint(2,5)) if is_blur else grid
            sigma = rng.uniform(.012,.045) if stress else rng.uniform(0,.012)
            image = [[min(1,max(0,v+rng.gauss(0,sigma))) for v in row] for row in image]
            yield f"{seed}-{i}-{int(is_blur)}", int(not is_blur), image


def choose_threshold(pairs):
    """Select only using validation labels, never test labels."""
    vals = sorted(set(s for s,_ in pairs))
    candidates = [vals[0]-1e-9] + [(a+b)/2 for a,b in zip(vals,vals[1:])] + [vals[-1]+1e-9]
    return max(candidates, key=lambda t: (sum((s>=t)==y for s,y in pairs), -t))


def metrics(pairs, threshold):
    tp = tn = fp = fn = 0
    for score,y in pairs:
        pred = score >= threshold
        if pred and y: tp += 1
        elif pred: fp += 1
        elif y: fn += 1
        else: tn += 1
    return {"accuracy": (tp+tn)/len(pairs), "sharp_accepted":tp,
            "blur_rejected":tn,"blur_accepted":fp,"sharp_rejected":fn,
            "blur_recall":tn/max(1,tn+fp)}


def write_pgm(path, grid):
    h,w = dimensions(grid)
    Path(path).write_text(f"P2\n{w} {h}\n255\n" + "\n".join(" ".join(str(round(min(1,max(0,x))*255)) for x in row) for row in grid)+"\n")


def read_pgm(path):
    tokens = " ".join(line.split("#",1)[0] for line in Path(path).read_text().splitlines()).split()
    if len(tokens)<4 or tokens[0]!="P2":
        raise ValueError("only ASCII P2 PGM is supported")
    w,h,maximum=map(int,tokens[1:4])
    if w<5 or h<5 or not 1<=maximum<=65535 or len(tokens)!=4+w*h:
        raise ValueError("invalid PGM dimensions or sample count")
    data=list(map(int,tokens[4:]))
    if any(not 0<=x<=maximum for x in data):
        raise ValueError("sample outside declared range")
    return [[data[y*w+x]/maximum for x in range(w)] for y in range(h)]


def benchmark(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    splits = {"validation": list(synthetic_pairs(117,40)), "test":list(synthetic_pairs(219,60)),
              "stress":list(synthetic_pairs(337,60,True))}
    cached = {name:[(ident,y,scores(im)) for ident,y,im in samples] for name,samples in splits.items()}
    result={"seeds":{"validation":117,"test":219,"stress":337},
            "counts":{k:len(v) for k,v in cached.items()},"methods":{}}
    for method in ("raw_laplacian","normalized"):
        t=choose_threshold([(s[method],y) for _,y,s in cached["validation"]])
        result["methods"][method]={"threshold":t, **{
            name:metrics([(s[method],y) for _,y,s in rows],t) for name,rows in cached.items()}}
    (out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    examples=splits["test"][:2]+splits["stress"][:2]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="285" viewBox="0 0 760 285">',
         '<rect width="760" height="285" fill="#101827"/>',
         '<text x="24" y="29" font-family="sans-serif" fill="#e5efff" font-size="19">Convolution focus QA | unseen synthetic examples</text>']
    for i, (ident,y,im) in enumerate(examples):
        x0=25+i*185
        s=scores(im)
        for r,row in enumerate(im):
            for c,v in enumerate(row):
                k=round(v*255);svg.append(f'<rect x="{x0+c*6}" y="{45+r*6}" width="6" height="6" fill="rgb({k},{k},{k})"/>')
        category="clean" if i<2 else "stress"
        pred=s["normalized"] >= result["methods"]["normalized"]["threshold"]
        label="sharp" if y else "blurred"
        verdict="accept" if pred else "review"
        svg.append(f'<text x="{x0}" y="211" fill="#a5f3fc" font-family="sans-serif" font-size="13">{category} / {label}</text>')
        svg.append(f'<text x="{x0}" y="230" fill="#ffffff" font-family="sans-serif" font-size="12">raw {s["raw_laplacian"]:.4f}</text>')
        svg.append(f'<text x="{x0}" y="247" fill="#ffffff" font-family="sans-serif" font-size="12">norm {s["normalized"]:.4f}</text>')
        svg.append(f'<text x="{x0}" y="265" fill="#a5f3fc" font-family="sans-serif" font-size="12">{verdict}</text>')
        write_pgm(out/f"{category}-{label}.pgm",im)
    svg.append('</svg>')
    (out/"focus-examples.svg").write_text("\n".join(svg))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    b=sub.add_parser("benchmark"); b.add_argument("--out",default="results")
    c=sub.add_parser("inspect"); c.add_argument("image"); c.add_argument("--calibration",default="results/metrics.json")
    args=p.parse_args()
    if args.command=="benchmark":
        print(json.dumps(benchmark(args.out),indent=2))
    else:
        values=scores(read_pgm(args.image))
        thresholds=json.loads(Path(args.calibration).read_text())["methods"]
        print(json.dumps({name:{"score":score,"decision":"accept" if score>=thresholds[name]["threshold"] else "review"}
                          for name,score in values.items()},indent=2))

if __name__=="__main__":
    main()
