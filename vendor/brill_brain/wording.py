"""Word families, compounds and everyday synonyms for zero-model SQLite FTS5 expansion.

Self-contained stdlib module (no ML models, no database dependency). Expands queries
so terms like `mfa` match `2fa`, `headphones` match `headset`, and `organised` matches `organized`.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

_RAW = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_WORD = re.compile(r"[^\W_]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_CONTRACTION = re.compile(r"'(?:t|re|ve|ll|d|m)$")


def _word_set(text: str) -> frozenset[str]:
    return frozenset(text.split())


_WHOLE_CONTRACTIONS = _word_set(
    "cant wont dont doesnt didnt isnt arent wasnt werent havent hasnt hadnt shouldnt wouldnt couldnt mustnt lets im ive ill id youre youve youll youd were weve well wed theyre theyve theyll theyd hes shes its whats whos wheres whens whys hows thats theres heres"
)


ASKING = _word_set("""
what whats who whos whom whose when where why how which tell show give find know remind please could would should shall can may
might must will do does did done doing is are was were be been being am has have had having get got gets getting go goes going gone went let
lets want wants wanted need needs needed make makes made making help helps about regarding concerning re any anything something
everything nothing anyone someone everyone nobody anybody somebody everybody say said says saying mean means just also really actually
ok okay yes yeah no not hi hey hello thanks thank dear regards i me my mine we us our ours you your yours he him his she her hers they
them their theirs it its this that these those there here a an the and or but if so then than as at by for from in into of off on onto
out over to up with without within per via vs versus all both each every few more most other others some such only own same too very
s t d ll re ve m much many lot lots bit well like look looks use used using put take takes come comes came think see quick quickly
maybe perhaps else instead ever never always again back around between because while during before after until since above below
thing things way ways kind sort whole able sure right correct best better good great nice
""")

FAINT = _word_set(
    "latest current currently now today tonight still status update updates new newest recent recently soon yet already last next moment"
)
RECENT = re.compile(
    r"\b(?:latest|current(?:ly)?|now(?:adays)?|today|tonight|still|recent(?:ly)?|newest|most recent|so far|this (?:week|month|morning|afternoon)|updates?|these days)\b",
    re.I,
)

_FAMILIES = """
approve approved approves approving approval approvals | authorise authorised authorize authorized authorisation authorization
decide decided decides deciding decision decisions | deploy deployed deploys deploying deployment deployments
renew renewed renews renewing renewal renewals | migrate migrated migrates migrating migration migrations
install installed installs installing installation | pay paid pays paying payment payments | buy bought buys buying
ship shipped ships shipping shipment shipments | deliver delivered delivers delivering delivery deliveries
choose chose chosen choosing choice choices | send sent sends sending | write wrote written writing writes | meet met meeting meetings meets
begin began begun beginning begins | spend spent spending spends | sell sold selling sells sale sales | hold held holding holds | lose lost losing loss losses
break broke broken breaking breakage breaks | build built building builds | keep kept keeping keeps | leave left leaving | take took taken taking
hire hired hiring hires | cancel cancelled canceled cancelling canceling cancellation cancels | configure configured configuration configurations
reserve reserved reservation reservations | propose proposed proposal proposals | sign signed signs signing signature signatures
expire expired expires expiry expiration expiring | arrive arrived arrives arrival arrivals arriving | fail failed fails failing failure failures
own owned owns owning owner owners ownership | analyse analysed analyze analyzed analysis analyses | teach taught teaching | catch caught catching
fly flew flown flying flight flights | drive drove driven driving driver drivers | eat ate eaten eating | drink drank drunk drinking
grow grew grown growing growth | freeze froze frozen freezing freezes | steal stole stolen theft | swap swapped swaps swapping
run ran running runs | begin start starting | win won winning wins winner winners | cut cutting cuts | set setting sets settings
compare compared comparing comparison comparisons | reduce reduced reducing reduction reductions | increase increased increasing increases
produce produced producing production | explain explained explanation explanations | recommend recommended recommendation recommendations
register registered registration registrations registering | subscribe subscribed subscription subscriptions | enrol enroll enrolled enrolment enrollment
allocate allocated allocation allocations | escalate escalated escalation escalations | integrate integrated integration integrations
inspect inspected inspection inspections | invest invested investment investments | retain retained retention | maintain maintained maintenance
comply complied compliant compliance | certify certified certification certifications certificate certificates | insure insured insurance
estimate estimated estimates estimating estimation | resign resigned resignation | promote promoted promotion promotions | transfer transferred transfers transferring
person people | child children | man men | woman women | foot feet | tooth teeth | half halves | shelf shelves | knife knives | leaf leaves
monday mondays | tuesday tuesdays | wednesday wednesdays | thursday thursdays | friday fridays | saturday saturdays | sunday sundays
"""

_SYNONYMS = """
headset headphones earphones earbuds headphone | laptop notebook macbook chromebook | monitor screen display | phone mobile handset cellphone smartphone telephone
server node host machine | database db datastore | repository repo codebase | kubernetes k8s | postgresql postgres | javascript js | wifi wireless wlan
password passcode credential login passphrase | mfa 2fa two_factor multi_factor | backup snapshot | outage downtime disruption | incident event
bug defect fault glitch | ticket case | cpu processor | gpu graphics_card | memory ram | disk storage drive ssd | latency lag delay
keyboard keypad | mouse trackpad | printer copier photocopier | webcam camera | cable cord lead | charger adapter adaptor power_supply | router gateway modem
invoice bill | cost price fee charge rate | budget allocation | salary pay wage compensation remuneration | refund reimbursement
expense expenses spending | revenue income turnover | sales sale | profit margin earnings | discount reduction rebate | deposit down_payment | tax vat gst
contract agreement | vendor supplier provider | customer client | staff employee personnel headcount team_member | manager boss supervisor line_manager
colleague coworker teammate | contractor freelancer consultant | candidate applicant | recruit hire recruitment | onboarding induction orientation
holiday vacation annual_leave pto time_off day_off leave | absence sick_leave sick_day | deadline due_date cutoff cut_off | shift rota roster schedule availability
launch release rollout golive go_live | deploy ship | meeting call sync catchup catch_up huddle | appointment booking reservation | agenda running_order
approval signoff sign_off green_light authorisation go_ahead | approver reviewer signoff_owner | permission consent clearance | rule policy guideline | procedure process protocol sop
car vehicle automobile | van truck lorry | bike bicycle cycle | flat apartment unit | house home | rent lease tenancy | landlord letting_agent
doctor gp physician | dentist dental orthodontist | vet veterinarian | hospital clinic | medicine medication prescription drug tablet | jab vaccine vaccination injection
allergy allergic intolerance | child kid son daughter children kids | parent mum dad mother father mom | wife husband spouse | baby infant newborn
photo picture image photograph | document doc file paper paperwork | email mail | letter correspondence | spreadsheet workbook excel_sheet | presentation slides slide_deck slideshow deck
warehouse depot distribution_centre | shipment delivery parcel package consignment | factory plant | shop store outlet | office workplace
training course workshop lesson class | hotel accommodation lodging | flight plane | train rail | taxi cab | airport terminal | passport travel_document
insurance cover policy_cover | electricity power | water plumbing | heating boiler radiator | air_conditioning aircon cooling | coffee espresso | tea brew
rubbish trash garbage waste bin | lift elevator | stairs staircase stairwell | toilet bathroom restroom washroom | kitchen canteen cafeteria | parking car_park carpark parking_lot
fridge refrigerator | freezer deep_freeze | sofa couch settee | cupboard cabinet closet wardrobe | desk workstation | chair seat | school college | exam test assessment
lunch midday_meal | dinner supper evening_meal | breakfast morning_meal | restaurant bistro | party celebration | birthday bday | wedding marriage | gift present
size dimensions measurement | speed performance pace | goal objective purpose aim target | problem issue trouble | feature functionality | software app application program tool
weekend saturday sunday | evening night | fortnight two_weeks | quarter quarterly | annual yearly | monthly every_month | weekly every_week | daily every_day
noise loud noisy | cold chilly | hot warm | cheap inexpensive low_cost | expensive costly pricey | fast quick rapid | slow sluggish | broken faulty damaged | empty vacant unoccupied
start begin commence kick_off kickoff | finish end complete conclude | stop halt cease | delay postpone defer push_back | bring_forward expedite | cancel call_off scrap
fix repair mend resolve | replace swap substitute | move relocate relocation | remove delete erase | keep retain retention store preserve | join merge combine | split divide separate | check verify inspect review
buy purchase order procure | sell resale | borrow loan | lend loan_out | return send_back give_back | choose select pick opt | reject decline refuse turn_down
address location whereabouts | entrance door entry way_in | key fob keycard access_card badge | alarm siren | guard security_guard | reception front_desk receptionist
summary recap overview digest | report write_up writeup | minutes meeting_notes | feedback comments response | complaint grievance | survey questionnaire poll | newsletter bulletin
logo emblem | brand branding | advert advertisement ad advertising | website web_site site webpage | blog article post | social_media socials | audience readership
risk hazard threat | breach leak compromise | vulnerability weakness security_hole | encryption encrypted | audit inspection | regulation regulatory legislation | gdpr data_protection
duplicate double duplicated | reconcile clean_up deduplicate | heading title headline | revert rollback undo backout | collect pickup pick_up | overwrite append_only immutable | interpreter runtime version | wording spelling phrasing | release binary binaries | patch patches change changes | entry entries journal ledger | diet dietary allergen | limit ceiling cap maximum
pram stroller buggy | timezone tz | make made maker manufacturer builder craft crafted | sew sewing sewed stitch stitching stitched stitcher | stash stashed stow stowed keep kept store stored left | pick picks plectrum plectra | wide width broad breadth | heavy weight weigh weighs mass | capacity volume | mesh aperture opening hole holes | monocular telescope optics
"""

_COMPOUNDS = """
go_live set_up log_in log_on log_out sign_up sign_off sign_in sign_out check_in check_out kick_off follow_up roll_out hand_over stand_up catch_up break_down on_call
time_sheet time_line data_centre data_center data_base e_mail wi_fi on_boarding off_boarding web_site web_page web_cam work_flow work_shop work_place road_map white_board
head_count pay_roll pay_slip down_time up_time over_time life_cycle end_point fire_wall key_board lap_top note_book head_set head_phones smart_phone voice_mail play_book run_book
hot_fix back_up back_log clean_up start_up shut_down look_up pop_up pick_up drop_off cut_off cut_over fall_back fail_over roll_back hand_book spread_sheet white_paper
land_line air_con car_park walk_through read_me code_base pass_word pass_code user_name host_name file_name time_zone time_stamp work_around turn_around tool_kit tool_box
check_list short_list white_list allow_list block_list wait_list news_letter head_line dead_line guide_line base_line pipe_line frame_work net_work fire_drill house_keeping
store_room show_room board_room meeting_room boiler_room class_room note_pad post_code zip_code bar_code hard_ware soft_ware open_source on_site off_site part_time full_time
week_end mid_day mid_week birth_day air_port sea_port rail_way high_way foot_path stair_case door_bell key_card name_tag dress_code lunch_time night_shift day_care child_care
health_care skin_care sick_leave drive_way sun_screen sun_glasses tooth_brush dish_washer micro_wave tea_pot cook_book pay_day buy_out lay_out sell_out hand_out
"""

_NICKNAMES = """
elizabeth liz lizzie beth betty eliza libby | robert rob bob bobby robbie | william will bill billy liam | richard rick dick rich richie
james jim jimmy jamie | michael mike mick mikey | katherine kate katie kathy kat | catherine cathy cat kate katie | kathryn kate katie kathy | thomas tom tommy
anthony tony | steven steve | stephen steve | david dave davey | daniel dan danny | samuel sam sammy | samantha sam sammie
alexander alex xander sasha | alexandra alex lexi sasha sandra | nicholas nick nicky | christopher chris topher | christina chris tina christie | christine chris tina
matthew matt | joseph joe joey | benjamin ben benji | andrew andy drew | edward ed eddie ted ned | gregory greg | jennifer jen jenny
jessica jess jessie | margaret maggie meg peggy marge | susan sue suzie | victoria vicky tori | abigail abby gail | eleanor ellie nell nora
frederick fred freddie | gabriel gabe | henry harry hank | john jack johnny jon | jonathan jon jonny | jacob jake | jeffrey jeff | joshua josh
lawrence larry laurie | leonard len leo lenny | maximilian max | maxwell max | nathaniel nate nat nathan | patrick pat paddy | patricia pat trish patty tricia
peter pete | raymond ray | ronald ron ronnie | theodore theo ted teddy | timothy tim timmy | walter walt | zachary zach zack
cynthia cindy | deborah deb debbie | barbara barb babs | angela angie | rebecca becky bec becca | dorothy dot dottie | gwendolyn gwen
joanne jo | josephine jo josie | kimberly kim | amanda mandy | melissa mel missy | melanie mel | natalie nat | pamela pam | penelope penny
sandra sandy | stephanie steph | theresa tess terry | valerie val | vivian viv | charles charlie chuck | charlotte charlie lottie
francis frank | francesca fran frankie | isabella izzy bella | madeleine maddie | oliver ollie | olivia liv livvy | philip phil | rafael raf rafa
geoffrey geoff | douglas doug | donald don donnie | gerald gerry jerry | harold hal harry | vincent vince vinny | arthur art artie | albert al bert | alfred alf alfie fred
caroline carrie caro | jacqueline jackie | judith judy | lucille lucy | marjorie marge | priscilla cilla | rosemary rose rosie | winifred winnie | yvonne vonnie
"""

_ALSO_WORDS = _word_set("""
will bill mark may april june august grace hope faith joy art rob pat drew dot ray jack penny sandy max rich nick gene guy miles chase
hunter mason carter cooper baker frank grant dean earl duke rose ivy lily daisy violet ruby amber jade pearl crystal olive iris heather
holly basil sage robin jay martin cat kit bob dick peg sue van al lee long young king page stone wood hill brook banks field rivers day
summer autumn winter wren sky star angel christian jordan israel chance rusty ed ned ted jo sam bishop price cross marsh lane bond power
victor don hank harry jerry gail carol bell cook ford fox green brown black white gray grey gold silver walker porter parker turner
taylor smith potter weaver shepherd archer fisher gardener major noble sharp short small little rice bean berry forest glen dale cliff
reed rush storm snow frost rain bird crane drake falcon finch swan wolf lamb pace church temple abbey tower gates wall street park
castle bridge
""")

COMMON_ACRONYMS = _word_set("""
us uk eu un ai it hr pr qa tv pc ok am pm id ui ux ceo cto cfo coo ciso cio cpo vp svp evp md faq pdf api url gps dna usa nasa bbc fbi cia imf who nhs
gst vat gdp kpi okr roi sla rfp rfi nda po eta fyi asap diy vip atm suv led lcd usb cpu gpu ram ssd ios sms mms dvd cd dj mc mr mrs ms dr st
""")


def _groups(table: str) -> list[tuple[str, ...]]:
    return [
        tuple(word.replace("_", " ") for word in part.split())
        for line in table.splitlines()
        for part in line.split("|")
        if part.split()
    ]


_FAMILY_OF: dict[str, tuple[str, ...]] = {}
for _group in _groups(_FAMILIES):
    for _one in _group:
        _FAMILY_OF.setdefault(_one, _group)

_SYNONYM_OF: dict[str, tuple[str, ...]] = {}
for _group in _groups(_SYNONYMS):
    for _one in _group:
        _SYNONYM_OF[_one] = tuple(dict.fromkeys((*_SYNONYM_OF.get(_one, ()), *(o for o in _group if o != _one))))

_NICKNAME_OF: dict[str, tuple[str, ...]] = {}
for _group in _groups(_NICKNAMES):
    for _one in _group:
        _NICKNAME_OF[_one] = tuple(dict.fromkeys((*_NICKNAME_OF.get(_one, ()), *(o for o in _group if o != _one))))

_APART: dict[str, str] = {item.replace(" ", ""): item for group in _groups(_COMPOUNDS) for item in group}
_LONGEST = max(term.count(" ") for term in (*_SYNONYM_OF, *_APART.values())) + 1
_NO_SINGULAR = _word_set(
    "news lens gas bus this has was its series species always perhaps yes plus less us is as thus status campus bonus virus census analysis basis chess glass class"
)
_NO_MORE = _word_set(
    "than that this with from have will would could should their there where when what which about after before under between"
)

_SPELLINGS = (
    ("isation", "ization"), ("ised", "ized"), ("ising", "izing"), ("ises", "izes"), ("ise", "ize"),
    ("ysed", "yzed"), ("yse", "yze"), ("our", "or"), ("ours", "ors"), ("oured", "ored"),
    ("tre", "ter"), ("tres", "ters"), ("ogue", "og"), ("ence", "ense"), ("aluminium", "aluminum"),
    ("cheque", "check"), ("grey", "gray"), ("mould", "mold"), ("tyre", "tire"), ("tyres", "tires"),
    ("programme", "program"),
)
_AMERICAN = _word_set("""
color colors colored favor favors favorite labor honor harbor harbors neighbor neighbors behavior behaviors center centers centered theater theaters meter
meters liter liters fiber catalog catalogs dialog license defense offense program tire tires
""")


@dataclass(frozen=True, slots=True)
class Token:
    start: int
    end: int
    raw: str
    word: str
    asking: bool = False


def fold(text: str) -> str:
    """Lowercase without combining accents, matching SQLite unicode61 folding."""
    norm = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()


def plain_quotes(text: str) -> str:
    return text.translate({0x2018: "'", 0x2019: "'", 0x02BC: "'", 0x201C: '"', 0x201D: '"'})


def words(text: str) -> list[str]:
    return _WORD.findall(fold(text))


def phrase(text: str) -> str:
    return " ".join(words(text))


def camel_split(text: str) -> str:
    return _CAMEL.sub(" ", text)


def tokens(text: str) -> list[Token]:
    out: list[Token] = []
    text = plain_quotes(text)
    for match in _RAW.finditer(text):
        raw = match.group(0)
        if "'" not in raw:
            w = fold(raw)
            out.append(Token(match.start(), match.end(), raw, w, w in _WHOLE_CONTRACTIONS))
            continue
        shortened = bool(_CONTRACTION.search(raw.lower())) or raw.lower().replace("'", "") in _WHOLE_CONTRACTIONS
        for at, part in enumerate(re.finditer(r"[^']+", raw)):
            word = fold(part.group(0))
            out.append(
                Token(
                    match.start() + part.start(),
                    match.start() + part.end(),
                    part.group(0),
                    word,
                    shortened or (at > 0 and word == "s"),
                )
            )
    return out


@lru_cache(maxsize=8192)
def singular(word: str) -> str:
    if len(word) < 4 or word in _NO_SINGULAR or not word.endswith("s") or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes", "zzes")):
        return word[:-2]
    return word[:-1]


def _doubles(word: str) -> bool:
    return 3 <= len(word) <= 4 and word[-1] not in "aeiouwxys" and word[-2] in "aeiou" and word[-3] not in "aeiou"


def _bases(word: str) -> list[str]:
    base = singular(word)
    for ending in ("ing", "ed"):
        stem = base[: -len(ending)]
        if base.endswith(ending) and len(stem) >= 3 and re.search("[aeiouy]", stem):
            if stem[-1] == stem[-2] and stem[-1] not in "ls":
                return [stem[:-1], base]
            if ending == "ed" and stem.endswith("i"):
                return [stem[:-1] + "y", base]
            return [stem, stem + "e", base]
    return [base]


def _spellings(word: str) -> list[str]:
    out: list[str] = []
    for british, american in _SPELLINGS:
        if word.endswith(british) and len(word) >= len(british) + (2 if len(british) < 5 else 0):
            out.append(word[: -len(british)] + american)
        elif word.endswith(american) and (
            word in _AMERICAN or (american.startswith(("iz", "yz")) and len(word) >= len(american) + 3)
        ):
            out.append(word[: -len(american)] + british)
    return out


@lru_cache(maxsize=8192)
def forms(word: str) -> tuple[str, ...]:
    if " " in word:
        first, _space, rest = word.rpartition(" ")
        said = [word, *(f"{first} {other}" for other in _spellings(rest))]
        return tuple(dict.fromkeys((*said, *(j for item in said if (j := item.replace(" ", "")) in _APART))))
    out = [word]
    # M6: Keep primary spelling variants (e.g. organized -> organised, organise) near the front so caps never drop them!
    out += _spellings(word)
    if word in _APART:
        out.append(_APART[word])
    if word in _FAMILY_OF:
        out += _FAMILY_OF[word]
    elif word.isalpha() and word.isascii() and len(word) >= 3 and word not in _NO_MORE:
        bases = _bases(word)
        for base in bases:
            out.append(base)
            out += _spellings(base)
        for base in bases:
            if base == bases[-1] and len(bases) > 1:
                out += [base] + ([base + "s"] if base.endswith("ing") else [])
                continue
            if base.endswith("e"):
                out += [base + "s", base + "d", base[:-1] + "ing"]
            elif base.endswith("y") and base[-2:-1] not in tuple("aeiou"):
                out += [base[:-1] + "ies", base[:-1] + "ied", base + "ing"]
            else:
                stem = base + base[-1] if _doubles(base) else base
                out += [base + ("es" if base.endswith(("s", "x", "z", "ch", "sh")) else "s"), stem + "ed", stem + "ing"]
    out += [other for form in tuple(out) for other in _spellings(form)]
    out += [apart for form in tuple(out) if form != word and (apart := _APART.get(form))]
    return tuple(dict.fromkeys(form for form in out if len(form) >= 2))[:14]


@lru_cache(maxsize=8192)
def synonyms(word: str) -> tuple[str, ...]:
    found: list[str] = []
    for form in dict.fromkeys((
        word,
        word.replace(" ", "") if " " in word else word,
        _APART.get(word, word),
        singular(word),
        *_bases(word),
        *_FAMILY_OF.get(word, ()),
    )):
        for other in _SYNONYM_OF.get(form, ()):
            if other not in found:
                found.append(other)
            # Include plural/inflected primary forms for everyday synonyms (e.g. refund -> refunds)
            if " " not in other and len(found) < 10:
                for inf in forms(other)[:3]:
                    if inf not in found:
                        found.append(inf)
        if len(found) >= 10:
            break
    mine = set(forms(word))
    return tuple(other for other in found if other not in mine)[:10]


def runs(found: list[Token], at: int) -> tuple[int, str] | None:
    for size in range(min(_LONGEST, len(found) - at), 1, -1):
        part = found[at : at + size]
        if any(token.asking for token in part):
            continue
        said = " ".join(token.word for token in part)
        if said in _SYNONYM_OF or _APART.get(said.replace(" ", "")) == said:
            return size, said
    return None


def nicknames(word: str, *, capitalized: bool = False) -> tuple[str, ...]:
    """Return everyday given-name equivalents (e.g. Liz -> Elizabeth), guarding ambiguous words like will/may/bill."""
    w = word.lower()
    if w not in _NICKNAME_OF:
        return ()
    if w in _ALSO_WORDS and not capitalized:
        return ()
    return _NICKNAME_OF[w][:6]


def query_groups(query: str, max_groups: int = 8) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Extract content terms from a query as (literal_forms, synonym_forms) pairs safe for FTS5.

    Faint time/state words (latest, current, recent, newest) steer ranking via `RECENT` rather than
    becoming required literal FTS5 terms when stronger content words exist.
    """
    found = tokens(query[:500])
    groups: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    faint_fallback: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    seen: set[str] = set()
    at = 0
    while at < len(found) and len(groups) < max_groups:
        run = runs(found, at)
        raw_tok = found[at].raw
        if run:
            term = run[1]
            at += run[0]
            split_camel = ""
            is_cap = False
        else:
            tok = found[at]
            at += 1
            if tok.asking or len(tok.word) < 2 or tok.word in ASKING:
                continue
            term = tok.word
            is_cap = bool(tok.raw and tok.raw[0].isupper())
            sc = phrase(camel_split(tok.raw))
            split_camel = sc if (sc and sc != term) else ""
        if term in seen:
            continue
        lit_items = list(forms(term))
        if split_camel and split_camel not in lit_items:
            lit_items.insert(1, split_camel)
        lit = tuple(dict.fromkeys(p for f in lit_items if (p := phrase(f))))[:14]
        syn_items = list(synonyms(term))
        if split_camel:
            for s in synonyms(split_camel):
                if s not in syn_items:
                    syn_items.append(s)
        for nk in nicknames(term, capitalized=is_cap):
            if nk not in syn_items:
                syn_items.append(nk)
        syns = tuple(dict.fromkeys(p for s in syn_items if (p := phrase(s)) and p not in lit))[:10]
        seen.add(term)
        if not lit:
            continue
        if term in FAINT and not split_camel:
            faint_fallback.append((lit, syns))
            continue
        groups.append((lit, syns))
    return groups if groups else faint_fallback[:max_groups]
