"""Collecte de texte en darija depuis des sources web autorisées.

Principes :
  * on ne visite que les domaines listés dans `configs/sources.yaml` /
    `web.allow_domains` ;
  * `robots.txt` est respecté (interdiction de téléchargement si Disallow) ;
  * un User-Agent identifiable est utilisé ;
  * chaque phrase conserve sa provenance exacte (URL, titre, date de
    collecte, licence de la source) ;
  * le HTML est nettoyé (script/style/nav/aside/footer/form/iframe) et l'on
    extrait le **corps de l'article** (et non la page entière) ;
  * le boilerplate récurrent est éliminé (mesuré sur les sites réels) ;
  * les doublons sont éliminés par empreinte du texte normalisé.

Corrections appliquées après tests réels (2026-11-15) :
  * goud.ma : la page entière ne renvoyait QUE du mobilier de site
    (« سياسة الخصوصية », « الأرشيف », « فريق گود »…). On extrait désormais le
    conteneur `article` / `.entry-content` / `.post-content` / `main`.
  * Wikipédia : le HTML renvoyait les infoboxes et les coordonnées ; on
    préfère l'API `extracts` (texte seul) et on nettoie le balisage wiki
    (`== titres ==`, `{{...}}`, `'''gras'''`, `[[liens]]`).
  * les phrases en tifinagh (ⴰⵎⵓⵔⴰⴽⵓⵛ) sont écartées : ce n'est pas de
    la darija.
"""
from __future__ import annotations

import hashlib
import re
import time
import urllib.parse
import urllib.robotparser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from ..text.normalize import fold_text, normalize_text
from ..utils import LOG, ensure_dir, write_csv

try:  # pragma: no cover
    import requests
    from bs4 import BeautifulSoup

    HAS_WEB = True
except Exception:  # pragma: no cover
    requests = None
    BeautifulSoup = None
    HAS_WEB = False


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟…])\s+|\n{2,}")
TIFINAGH = re.compile(r"[\u2d30-\u2d7f]")

# --------------------------------------------------------------------------- #
# Boilerplate mesuré sur les sites réels
# --------------------------------------------------------------------------- #
BOILERPLATE_MARKERS: List[str] = [
    # goud.ma
    "تخطى الى المحتوى", "سياسة الخصوصية", "فريق گود", "الأرشيف", "للتواصل",
    "من نحن", "apple store", "google store", "روابط سريعة",
    "جريدة إلكترونية مغربية شاملة", "انشر خبرا", "شارك الخبر", "تعليقات",
    "الصفحة الرئيسية", "المدونة", "الخدمات", "دعوة", "اشترك", "تابعنا",
    "انقر هنا", "شاركوا معنا", "نسخة من المحتوى", "المصدر",
    # générique
    "cookie", "javascript", "toggle", "navigation", "connexion", "inscription",
    "recherche", "publicité", "lire la suite", "read more", "subscribe",
    "newsletter", "advertisement", "all rights reserved", "tous droits réservés",
    "copyright", "mentions légales", "politique de confidentialité",
    "activez javascript", "votre navigateur",
]

# Conteneurs de contenu, par ordre de préférence (mesuré sur WordPress)
BODY_SELECTORS = [
    "article", "div.entry-content", "div.post-content", "div.td-post-content",
    "div.article-content", "div.single-post-content", "main", "div.content",
    "div#content", "div.post-body", "div.blog-content",
]


@dataclass
class WebPhrase:
    id: str
    text_original: str
    url: str
    domain: str
    title: str
    license: str
    source_id: str
    retrieved_at: str
    content_hash: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text_original": self.text_original,
            "url": self.url,
            "domain": self.domain,
            "title": self.title,
            "license": self.license,
            "source_id": self.source_id,
            "retrieved_at": self.retrieved_at,
            "content_hash": self.content_hash,
            **self.extra,
        }


# --------------------------------------------------------------------------- #
# Robots & fetching
# --------------------------------------------------------------------------- #
class RobotsCache:
    def __init__(self, user_agent: str, timeout: int = 10):
        self.user_agent = user_agent
        self.timeout = timeout
        self._parsers: Dict[str, urllib.robotparser.RobotFileParser] = {}

    def allowed(self, url: str) -> bool:
        if not HAS_WEB:
            return False
        parsed = urllib.parse.urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base not in self._parsers:
            rp = urllib.robotparser.RobotFileParser()
            robots_url = urllib.parse.urljoin(base, "/robots.txt")
            # on récupère robots.txt AVEC notre User-Agent : certains sites
            # refusent l'agent par défaut d'urllib et renvoient une page qui
            # interdirait tout le site.
            content = fetch(robots_url, self.user_agent, timeout=self.timeout)
            if content:
                try:
                    rp.parse(content.splitlines())
                except Exception:
                    rp = urllib.robotparser.RobotFileParser()
            else:
                rp.set_url(robots_url)
                try:
                    rp.read()
                except Exception:
                    pass
            self._parsers[base] = rp
        rp = self._parsers[base]
        try:
            return rp.can_fetch(self.user_agent, url)
        except Exception:
            return True


def fetch(url: str, user_agent: str, timeout: int = 20) -> Optional[str]:
    if not HAS_WEB:
        LOG.error("requests / beautifulsoup4 non installés")
        return None
    headers = {"User-Agent": user_agent, "Accept-Language": "ar,fr;q=0.8"}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = resp.apparent_encoding or "utf-8"
        return resp.text
    except Exception as exc:
        LOG.warning("echec de telechargement %s : %s", url, exc)
        return None


NON_ARTICLE_URL = re.compile(
    r"(sitemap|\.xml$|\.rss$|\.atom$|/feed/|/wp-json/|/category/|/tag/|/author/"
    r"|/page/\d|/archives/|/search|/wp-admin|/wp-content|/cdn-cgi/|/login"
    r"|facebook|instagram|twitter|tiktok|youtube|linkedin|google|apple\.com"
    r"|mailto:|javascript:)",
    re.IGNORECASE,
)


def is_article_url(url: str) -> bool:
    return not NON_ARTICLE_URL.search(url or "")


def fetch_sitemap_urls(sitemap_url: str, user_agent: str, limit: int = 2000,
                       _depth: int = 0) -> List[str]:
    """Récupère les URLs d'articles d'un sitemap (l'index est suivi)."""
    if not HAS_WEB or _depth > 3:
        return []
    text = fetch(sitemap_url, user_agent)
    if not text:
        return []
    locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", text)
    if "<sitemapindex" in text:
        out: List[str] = []
        for sub in locs[:20]:
            out.extend(fetch_sitemap_urls(sub, user_agent, limit, _depth + 1))
        return [u for u in dict.fromkeys(out) if u.startswith("http")][:limit]
    pages = [u for u in locs if is_article_url(u)]
    return pages[:limit]


# --------------------------------------------------------------------------- #
# Nettoyage HTML
# --------------------------------------------------------------------------- #
def clean_html(html: str) -> str:
    """Supprime la navigation et le bruit, renvoie le texte visible."""
    if not HAS_WEB:
        return re.sub(r"<[^>]+>", " ", html)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form",
                     "iframe", "noscript", "svg", "button", "select", "figure"]):
        tag.decompose()
    for tag in soup.find_all(["p", "h1", "h2", "h3", "h4", "li", "blockquote", "td"]):
        tag.append("\n")
    text = soup.get_text("\n")
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def extract_article_body(html: str) -> str:
    """Extrait le **corps de l'article** (et non la page entière).

    On choisit le conteneur qui contient le plus de texte parmi les
    sélecteurs connus ; à défaut, on retombe sur tout le document nettoyé.
    """
    if not HAS_WEB:
        return clean_html(html)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form",
                     "iframe", "noscript", "svg", "button", "select"]):
        tag.decompose()

    best_text, best_len = "", 0
    for selector in BODY_SELECTORS:
        try:
            elements = soup.select(selector)
        except Exception:
            elements = []
        for element in elements:
            text = element.get_text("\n", strip=True)
            if len(text) > best_len:
                best_len, best_text = len(text), text
        if best_len > 400:
            break

    if not best_text:
        best_text = soup.get_text("\n", strip=True)

    lines = [ln.strip() for ln in best_text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def extract_title(html: str) -> str:
    if not HAS_WEB:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else ""


def clean_wiki_markup(text: str) -> str:
    """Nettoie le balisage MediaWiki (titres de section, liens, gabarits)."""
    text = re.sub(r"==+\s*(.*?)\s*==+", r"\1", text)
    text = re.sub(r"\{\{.*?\}\}", " ", text, flags=re.S)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = text.replace("'''", "").replace("''", "")
    return text


# --------------------------------------------------------------------------- #
# Découpage & filtrage
# --------------------------------------------------------------------------- #
def split_sentences(text: str) -> List[str]:
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    if not text:
        return []
    raw = SENTENCE_SPLIT_RE.split(text)
    out: List[str] = []
    for part in raw:
        part = part.strip()
        if not part:
            continue
        if len(part) > 220:
            pieces = re.split(r"(?<=،)\s*", part)
            buf = ""
            for p in pieces:
                if len(buf) + len(p) < 200:
                    buf = (buf + " " + p).strip()
                else:
                    if buf:
                        out.append(buf.strip())
                    buf = p.strip()
            if buf:
                out.append(buf.strip())
        else:
            out.append(part)
    return [s for s in out if s]


def count_words(text: str) -> int:
    return len([t for t in re.split(r"\s+", text or "") if t])


def is_boilerplate(text: str) -> bool:
    low = (text or "").lower()
    return any(marker.lower() in low for marker in BOILERPLATE_MARKERS)


def looks_like_french(text: str) -> bool:
    t = (text or "").lower()
    french_markers = [" le ", " la ", " les ", " des ", " est ", " une ", " pour ",
                      " dans ", " que ", " qui ", " avec ", " sur ", " pas ", " plus ",
                      " nous ", " vous ", " ils ", " elle ", " sont ", " être ", " tout "]
    if any(m in t for m in french_markers):
        return sum(1 for m in french_markers if m in t) >= 3
    return False


# Marqueurs incontestables de la darija (2 points chacun)
DARIJA_STRONG = {
    "شنو", "شناو", "أشنو", "واش", "كيفاش", "علاش", "واخا", "صافي", "بزاف",
    "بزاف", "دابا", "غادي", "غاديا", "ماشي", "كنتي", "كنت", "كنا", "تاع",
    "ديال", "هاد", "هادي", "هادشي", "هاداك", "داك", "تلك", "مزيان", "لاباس",
    "واخ", "شحال", "فين", "نتا", "نتايا", "نتي", "هوما", "كان", "كيت",
    "كدير", "كداير", "كدير", "كيعطي", "كيمشي", "كات", "كاي", "متلا",
    "شي", "شوية", "شوي", "غير", "علاش", "فين", "بلا", "بلا ما", "يالله",
    "تسوح", "زوين", "زينة", "زوينين", "حمالة", "عيالات", "خويا", "خوتي",
    "لالة", "سيدي", "لول", "كيف", "بحال", "بوحدو", "بوحدها", "معايا",
    "نقي", "حشومة", "عفن", "شفته", "شفت", "عايش", "عيش", "كاس",
}
# Marqueurs faibles : aussi employés en arabe standard (1 point)
DARIJA_WEAK = {
    "الحين", "دخلت", "كيف", "باش", "ماش", "عل", "كت", "هاد", "هم", "دابا",
    "عند", "قبل", "بعد", "اليوم", "غدا", "شوية",
}


def darija_score(text: str) -> int:
    """Score de darija : 2 par marqueur fort, 1 par marqueur faible,
    +2 si la phrase contient des lettres propres à la darija (ڭ ڨ ڤ ڥ ݣ گ)."""
    if not text:
        return 0
    tokens = re.findall(r"[\u0600-\u06ff]+", text)
    score = sum(2 for t in tokens if t in DARIJA_STRONG)
    score += sum(1 for t in tokens if t in DARIJA_WEAK)
    if any(text.count(c) for c in "ڭڨڤڥݣگ"):
        score += 2
    return score


def is_darija(text: str, min_score: int = 2) -> bool:
    return darija_score(text) >= min_score


def filter_phrases(
    phrases: Iterable[str],
    cfg: Dict[str, Any],
) -> List[str]:
    min_chars = int(cfg.get("min_chars", 25))
    max_chars = int(cfg.get("max_chars", 220))
    min_words = int(cfg.get("min_words", 4))
    max_words = int(cfg.get("max_words", 40))
    markers = cfg.get("darija_markers", [])
    min_score = int(cfg.get("min_darija_score", 2))

    kept: List[str] = []
    for phrase in phrases:
        phrase = (phrase or "").strip()
        if not phrase:
            continue
        if len(phrase) < min_chars or len(phrase) > max_chars:
            continue
        if count_words(phrase) < min_words or count_words(phrase) > max_words:
            continue
        if TIFINAGH.search(phrase):
            continue
        if is_boilerplate(phrase):
            continue
        if re.search(r"https?://|www\.|@[a-z_]+|\b[A-Z]{2,}\b", phrase):
            continue
        if re.search(r"\d{1,3},\d{3}|\d+\.\d+°|°[NSEW]", phrase):
            continue
        if not re.search(r"[\u0600-\u06ff]", phrase):
            continue
        if looks_like_french(phrase):
            continue
        if not is_darija(phrase, min_score) and not any(m in phrase for m in markers):
            continue
        if not re.search(r"[.!?؟]$", phrase):
            phrase = phrase + "."
        kept.append(phrase)
    return kept


# --------------------------------------------------------------------------- #
# Crawler
# --------------------------------------------------------------------------- #
class WebTextCollector:
    def __init__(self, cfg: Dict[str, Any], out_dir: Path, source_meta: Optional[Dict[str, Any]] = None):
        self.cfg = cfg
        self.out_dir = out_dir
        self.source_meta = source_meta or {}
        self.user_agent = cfg.get("user_agent", "darija-tts-dataset/0.1")
        self.delay = float(cfg.get("delay_seconds", 1.5))
        self.respect_robots = bool(cfg.get("respect_robots", True))
        self.robots = RobotsCache(self.user_agent)
        self.seen: Set[str] = set()
        self.rows: List[Dict[str, Any]] = []

    # -- phrases ---------------------------------------------------------- #
    def collect_from_html(self, html: str, url: str, title: str = "",
                          body_only: bool = True) -> List[str]:
        text = extract_article_body(html) if body_only else clean_html(html)
        text = clean_wiki_markup(text)
        sentences = split_sentences(text)
        phrases = filter_phrases(sentences, self.cfg)
        domain = urllib.parse.urlparse(url).netloc
        retrieved = datetime.now(timezone.utc).isoformat()
        for phrase in phrases:
            norm = fold_text(phrase, "medium")
            digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()
            if digest in self.seen:
                continue
            self.seen.add(digest)
            pid = f"web_{digest[:12]}"
            self.rows.append(
                {
                    "id": pid,
                    "text_original": phrase,
                    "url": url,
                    "domain": domain,
                    "title": title,
                    "license": self.source_meta.get("license", "unknown"),
                    "source_id": self.source_meta.get("id", "web"),
                    "retrieved_at": retrieved,
                    "content_hash": digest,
                    "source_detail": "web_text",
                }
            )
        return phrases

    # -- pages ------------------------------------------------------------ #
    def crawl(self, urls: Sequence[str], max_pages: Optional[int] = None) -> List[Dict[str, Any]]:
        max_pages = max_pages or int(self.cfg.get("max_pages_per_domain", 200))
        per_domain: Dict[str, int] = {}
        for url in urls:
            domain = urllib.parse.urlparse(url).netloc
            if per_domain.get(domain, 0) >= max_pages:
                continue
            if not is_article_url(url):
                continue
            if self.respect_robots and not self.robots.allowed(url):
                LOG.info("robots.txt interdit %s : ignoree", url)
                continue
            html = fetch(url, self.user_agent)
            per_domain[domain] = per_domain.get(domain, 0) + 1
            if not html:
                continue
            title = extract_title(html)
            self.collect_from_html(html, url, title)
            time.sleep(self.delay)
        return self.rows

    # -- sitemap ----------------------------------------------------------- #
    def crawl_sitemap(self, sitemap_url: str, max_pages: Optional[int] = None) -> List[Dict[str, Any]]:
        max_pages = max_pages or int(self.cfg.get("max_pages_per_domain", 200))
        urls = fetch_sitemap_urls(sitemap_url, self.user_agent, limit=max_pages * 3)
        LOG.info("sitemap %s : %d URLs", sitemap_url, len(urls))
        return self.crawl(urls, max_pages)

    # -- écriture ----------------------------------------------------------- #
    def save(self, filename: str = "web_text.csv") -> Path:
        ensure_dir(self.out_dir)
        path = self.out_dir / filename
        write_csv(path, self.rows)
        LOG.info("%d phrases web ecrites dans %s", len(self.rows), path)
        return path
