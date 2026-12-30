/**
 * Offline vocabulary for word prediction. Words are listed in approximate
 * frequency order (most common first) — rank is converted to a Zipf-like
 * weight. Compiled by hand for conversational English; no external data.
 */

export const ENGLISH_WORDS = `
the i you to a and it is that of in me my what we be have do not this for are on with your can was just so no yes
know he but all like get they she will at go if there now would about here one up out how good want there's
please thank thanks hello hi okay ok need help water well right think time see come make love take back
from could some more say did had when as who an or then him her them our us his them going been really
because very much sure too also tell feel today tomorrow yesterday where why which way day night home
let need call wait sorry fine bad better great nice happy sad tired hungry thirsty pain hurt cold hot
sleep eat drink food doctor nurse medicine family mother father mom dad brother sister son daughter friend
wife husband baby child children people man woman person name morning afternoon evening goodbye bye
something nothing anything everything someone anyone everyone again still already always never maybe
only even any other new old first last long little big small many few next same different own
work school room bed bathroom toilet chair table door window light phone tv television music book
water tea coffee milk juice breakfast lunch dinner bread rice fruit apple medicine pills
help me stop start open close turn on off up down left right here there inside outside
can't don't won't isn't aren't didn't doesn't wasn't i'm i've i'll i'd it's that's what's you're we're they're
am is are was were be been being has have had do does did done go goes went gone come came give gave given
get got make made take took taken see saw seen know knew known think thought say said tell told ask asked
feel felt look looked find found use used try tried leave left put keep kept bring brought hold held
need needed want wanted like liked love loved hate wait waited stay stayed move moved sit stand lie
walk run read write wrote speak spoke talk talked listen hear heard watch play played live lived
change changed show showed help helped happen happened remember forget forgot understand understood
meet met pay paid buy bought sell send sent receive learn learned teach taught finish finished
mean meant believe hope hoped wish wished worry worried care cared miss missed visit visited
clean wash dress shower bath brush teeth hair face hand hands arm arms leg legs foot feet head back
stomach chest throat eyes ear ears nose mouth skin heart breathe breathing breath air blanket pillow
uncomfortable comfortable itchy dizzy sick nauseous fever headache ache sore tired weak strong better worse
yes no maybe please thanks sorry excuse okay alright sure fine great good bad awful terrible wonderful
what when where who whom whose why how which while until since before after during about above below
over under between through into onto toward against without within along across behind beside near far
one two three four five six seven eight nine ten hundred thousand first second third half dozen
monday tuesday wednesday thursday friday saturday sunday week weekend month year hour minute minutes hours
now soon later early late often sometimes usually today tonight tomorrow morning noon midnight
time clock date birthday holiday party meeting appointment visit visitor visitors message email letter
very really quite rather too enough almost just only also even still yet already ever never
happy sad angry scared afraid nervous excited calm bored lonely glad proud upset confused
quiet loud bright dark warm cool wet dry hard soft heavy light clean dirty full empty open closed
red blue green yellow black white brown pink purple orange gray color
car bus train taxi walk drive ride trip outside garden park shop store market hospital church temple
money price cost cheap expensive free busy available ready important problem question answer idea
thing things place world country city house life part story job business company group number fact
news game games movie movies song songs picture photo video internet computer laptop charger battery
glasses hearing aid wheelchair bed sheets clothes shirt pants socks shoes jacket coat hat
know understand agree disagree mean matter mind worry wonder guess suppose expect imagine
everybody somebody nobody anybody whatever whenever wherever however whoever
must should might may shall ought could would will can need dare
good morning good night good evening good afternoon how are you i am fine thank you
let's let us let me give me tell me show me call me help me excuse me
nurse caregiver carer doctor therapist appointment pharmacy prescription dose
ok good thanks yes no wait stop more less again later now
`;

/** Words given extra weight because they are common in assistive communication. */
export const COMMUNICATION_WORDS = new Set(
  `hi hello yes no please thank thanks help need water want pain hurt toilet bathroom bed sleep eat drink
   doctor nurse medicine tired hungry thirsty cold hot fine okay sorry wait stop more call family mom dad
   uncomfortable comfortable good morning night love you me i am feel`
    .split(/\s+/)
    .filter(Boolean),
);

/** Seed bigrams for next-word prediction: previous word → likely next words. */
export const SEED_BIGRAMS: Record<string, string[]> = {
  i: ['need', 'am', 'want', 'feel', 'love', 'have', 'think', 'can\'t', 'don\'t', 'will'],
  need: ['help', 'water', 'food', 'to', 'the', 'my', 'medicine', 'rest', 'a'],
  want: ['to', 'water', 'some', 'my', 'the', 'more'],
  am: ['fine', 'tired', 'hungry', 'thirsty', 'cold', 'in', 'okay', 'not', 'happy', 'feeling'],
  thank: ['you'],
  please: ['help', 'call', 'wait', 'come', 'stop', 'give', 'turn'],
  help: ['me', 'please'],
  how: ['are', 'is', 'do', 'about', 'much', 'long'],
  are: ['you', 'we', 'they'],
  good: ['morning', 'night', 'evening', 'afternoon', 'job'],
  can: ['you', 'i', 'we'],
  you: ['are', 'can', 'please', 'too', 'very'],
  call: ['my', 'the', 'me', 'a', 'doctor', 'nurse'],
  my: ['family', 'mom', 'dad', 'phone', 'medicine', 'glasses', 'head', 'back', 'name'],
  feel: ['tired', 'sick', 'better', 'good', 'pain', 'cold', 'hot', 'dizzy'],
  turn: ['on', 'off', 'the', 'me', 'up', 'down'],
  the: ['doctor', 'nurse', 'light', 'tv', 'door', 'window', 'bed'],
  in: ['pain', 'the', 'bed', 'a'],
  see: ['you', 'the', 'my'],
  love: ['you'],
  what: ['is', 'time', 'are', 'do', 'happened'],
  is: ['it', 'the', 'that', 'there'],
  too: ['cold', 'hot', 'loud', 'bright', 'much'],
  very: ['much', 'good', 'tired', 'happy'],
  not: ['now', 'yet', 'sure', 'good'],
  a: ['little', 'lot', 'bit', 'drink'],
  on: ['the', 'my'],
  how_are: ['you'],
};

export const START_WORDS = ['I', 'Yes', 'No', 'Please', 'Thank'];

/**
 * Multi-word completions offered as a whole card, keyed by the word they
 * start with (e.g. "than" → THANK, THANKS, THANK YOU).
 */
export const PHRASE_COMPLETIONS: Record<string, string[]> = {
  thank: ['thank you'],
  good: ['good morning', 'good night'],
  how: ['how are you'],
  excuse: ['excuse me'],
  see: ['see you later'],
  no: ['no thank you'],
  please: ['please help me'],
  call: ['call the nurse'],
  i: ['i need help', "i'm fine"],
  turn: ['turn off the light'],
  what: ["what's the time"],
  bathroom: ['bathroom please'],
  love: ['love you'],
};

/** Generic next words used when no bigram is known for the previous word. */
export const FALLBACK_NEXT = ['I', 'the', 'you', 'is', 'to', 'and', 'please'];

/** Optional Roman Hindi / Hinglish vocabulary. */
export const HINGLISH_WORDS = `
haan nahi hai hain ho hoon main mujhe mera meri mere aap aapka tum tumhara kya kaise kab kahan kyun kaun
theek accha acha bahut thoda zyada kam abhi baad pehle jaldi dheere ruko ruk chalo chal jao aao
paani khana chai doodh dawai dawa doctor dard sir pet neend bhookh pyaas thand garmi
chahiye karo kar karna karta karti raha rahi rahe hua hui gaya gayi diya liya dekho suno bolo
madad shukriya dhanyavaad namaste maaf kijiye please bas haanji ji nahin mat
ghar kamra bistar bathroom baahar andar upar neeche yahan wahan
maa papa bhai behen beta beti dost parivaar
subah shaam raat din kal aaj parso
achha thik sab kuch kuchh koi
`;

export const HINGLISH_BIGRAMS: Record<string, string[]> = {
  mujhe: ['paani', 'dawai', 'madad', 'neend', 'bhookh', 'dard', 'bathroom'],
  paani: ['chahiye', 'do', 'pilao'],
  theek: ['hai', 'hoon', 'nahi'],
  kaise: ['ho', 'hain', 'hai'],
  main: ['theek', 'thak', 'ghar'],
  kya: ['hua', 'hai', 'baat'],
  bahut: ['dard', 'accha', 'thand', 'garmi'],
  dard: ['hai', 'ho'],
  aap: ['kaise', 'kahan', 'kya'],
  madad: ['karo', 'chahiye'],
};
