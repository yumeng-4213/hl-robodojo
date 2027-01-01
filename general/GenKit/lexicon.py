"""Everyday knowledge: about how big ordinary things are (length, width, height in cm, as they usually lie or stand on a table).

A plain household vocabulary, written down from general knowledge. It says nothing about any task; a word that is missing only means "no idea how big"."""
SIZES = {}
for line in """
apple orange peach tomato lemon pear onion potato lime kiwi : 7 7 7
banana : 18 4 4
carrot cucumber eggplant corn : 17 4 4
strawberry grape cherry nut : 2.5 2.5 2.5
egg : 6 4.5 4.5
bread slice toast sandwich cookie biscuit : 10 9 1.5
loaf : 20 10 10
donut bagel burger hamburger cake bun : 9 9 4
bottle : 7 7 20
can tin : 6.5 6.5 11
jar : 8 8 11
carton milk : 8 8 18
cup mug : 9 8 9
glass beaker tumbler : 7 7 11
teapot kettle pot jug pitcher : 18 14 14
pan skillet : 35 22 5
bowl : 13 13 6
plate dish saucer : 19 19 2.5
vase : 9 9 18
spoon fork knife spatula ladle chopstick : 18 3 2
tongs : 27 7 5
whisk : 31 8 6
basket : 24 18 10
box bin container crate case toolbox chest : 24 17 10
dustbin trashcan wastebasket bucket pail : 20 20 24
tray : 30 20 2.5
drawer cabinet shelf : 25 20 15
rack stand holder : 18 12 14
toaster : 26 16 17
oven microwave : 40 30 25
lamp : 14 14 32
clock alarm : 10 6 10
phone smartphone remote controller calculator : 15 7 1.5
laptop notebook-computer tablet : 32 23 2.5
keyboard : 36 13 2.5
mouse : 8 5 3.5
headphone headset : 19 17 7
earphone : 6 5 3
camera : 12 7 8
charger adapter plug : 5 4 4
strip socket outlet : 22 6 4
cable cord : 15 12 2
monitor screen : 45 15 35
speaker : 10 10 14
battery : 5 1.5 1.5
bulb : 6 6 10
book notebook : 22 16 2.5
pen pencil marker crayon : 14 1.2 1.2
highlighter : 13 2.4 2
conch seashell : 9 7 5
eraser : 5 2.5 1.5
ruler : 20 3 .4
scissors : 17 7 1.5
stapler : 13 4 6
tape : 7.5 7.5 4
glue : 3.5 3.5 10
stamp : 4 4 6
card : 9 6 .3
paper envelope : 25 18 .2
sticker coin token chip : 2.5 2.5 .3
key : 6 2.5 .4
keyhole lock padlock : 5 4 5
hammer mallet : 26 10 4
screwdriver : 20 3 3
wrench spanner plier pliers : 18 5 1.5
screw bolt : 5 1.8 1.8
nail pin needle : 5 .5 .5
washer ring : 4 4 .7
drill : 20 7 18
saw : 35 10 2
brush toothbrush : 18 3 3
broom mop : 30 11 5
dustpan scoop shovel : 24 20 6
sponge soap : 10 7 3.5
towel cloth napkin : 25 25 1
shirt clothe clothes garment trouser sweater jacket : 42 40 1.5
sock glove : 20 9 1.5
shoe slipper boot sneaker : 26 10 10
hat cap : 25 18 11
bag backpack purse pouch : 28 18 20
wallet : 11 9 2
belt : 25 12 3
watch bracelet : 9 7 3
glasses : 14 5 4
umbrella : 28 6 6
ball : 6 6 6
marble bead pea : 1.5 1.5 1.5
dice die : 2 2 2
domino tile : 4 3 2
puzzle : 5 5 .5
block cube brick : 4 4 4
board plank : 16 5 1.5
stick rod bar dowel : 22 2 2
cone pyramid : 7 7 9
cylinder tube : 3 3 11
triangle prism : 5 5 4
star heart : 6 6 2
doll figure figurine statue robot toy bear : 7 6 11
car truck bus train : 11 5 5
plane airplane boat ship : 14 11 5
drum : 14 14 10
xylophone piano : 30 16 4
bell whistle : 6 6 7
candle : 5 5 9
flower plant : 12 12 22
frame picture photo : 20 15 2
mirror : 16 14 2
mat pad coaster : 12 12 .5
mousepad mousemat deskmat : 25 20 .5
button switch : 6 6 3
lever handle knob : 5 2 3
lid cover : 14 12 2
pillow cushion : 25 25 9
medicine pill : 2 1 1
syringe thermometer : 13 2 2
funnel : 10 10 10
hook hanger : 10 5 10
magnet : 4 2 2
stone rock pebble : 5 4 3
shell leaf feather : 6 5 1
number letter digit sign : 5 4 1.2
handbell : 8 8 16
mugrack cuprack mugtree mugholder : 16 16 35
trowel spade : 24 8 5
boxcutter cutter penknife : 15 3 2
corkscrew opener canopener bottleopener : 15 5 2.5
peeler grater : 18 6 3
masher turner skimmer strainer colander sieve : 26 9 5
rollingpin : 35 5 5
cleaver : 28 8 2.5
teaspoon tablespoon : 15 3.5 2
teacup : 9 8 6
wineglass goblet : 8 8 18
flask thermos tumblerflask waterbottle : 7 7 23
shaker saltshaker peppershaker : 4.5 4.5 9
ketchup mustard mayonnaise : 6 6 18
soda cola beer : 6.5 6.5 12
honey jam : 7 7 9
butter cheese : 10 6 4
chocolate candy lollipop : 9 5 2
chocolatebar candybar : 11 3.5 1.5
icecream popsicle : 14 6 4
pizza pie : 24 24 3
cupcake muffin : 7 7 6
croissant pretzel : 13 8 5
baguette : 30 6 6
sushi dumpling : 5 3.5 3
hotdog sausage : 15 4.5 4
steak meat ham : 14 10 2.5
fish shrimp crab lobster : 16 7 4
chicken duck turkey : 18 12 10
mushroom garlic ginger : 6 5 4.5
broccoli cauliflower cabbage lettuce : 13 12 11
pumpkin melon watermelon cantaloupe : 18 18 16
pineapple : 12 12 24
avocado mango papaya pomegranate coconut : 10 8 7.5
chili chilli : 9 2 2
bellpepper capsicum : 6.5 6 7
bean peanut almond walnut : 2.5 1.8 1.5
radish beet turnip : 6 5 5
zucchini leek asparagus : 19 4 4
plush teddy dinosaur unicorn : 15 10 12
duckling rubberduck : 8 7 7
animal dog cat horse cow pig sheep rabbit lion tiger elephant giraffe bird penguin frog turtle : 11 5 8
rocket spaceship : 8 8 15
tractor excavator bulldozer : 15 7 8
bicycle motorcycle scooter : 14 5 9
helicopter drone : 16 14 6
yoyo spinner : 7 7 3
rubikcube rubik : 5.7 5.7 5.7
football soccerball basketball volleyball : 20 20 20
baseball tennisball softball : 7 7 7
golfball pingpongball : 4 4 4
racket paddle bat : 26 15 3
dumbbell weight : 20 8 8
skateboard : 30 10 6
guitar violin ukulele : 32 11 5
flute trumpet harmonica : 24 5 4
microphone mic : 18 5 5
tambourine maraca : 16 14 5
headphones earmuffs : 19 17 7
earbuds airpods : 6 5 2.5
joystick gamepad console : 16 10 5
router modem harddrive powerbank : 13 8 2.5
flashlight torch lantern : 15 4 4
lighter matchbox : 7 3 1.5
usb dongle : 5 2.5 1.5
walkie walkietalkie : 14 7 2.5
printer projector : 25 20 12
fan : 18 12 22
iron : 24 11 13
hairdryer blowdryer : 20 8 18
razor shaver : 14 4.5 3
comb hairbrush : 19 5 3
toothpaste : 17 5 4
lotion shampoo conditioner detergent sanitizer perfume : 7 5 17
lipstick chapstick lipbalm : 7.5 2 2
nailclipper tweezers clipper : 8 2 1.5
cottonswab : 7.5 .5 .5
bandage bandaid : 7 2 .5
tissue : 22 12 8
toiletpaper : 11 11 10
plunger : 13 13 35
bathtub sink : 40 25 15
clothespin peg clip binderclip paperclip : 6 2 1.5
safetypin thumbtack pushpin : 3 1.2 1
spool thread yarn : 8 8 12
zipper : 2 2 .4
wrenchset toolkit : 26 18 8
axe hatchet : 30 12 3
chisel file awl : 20 3 2.5
clamp vise : 14 8 3.5
crowbar : 32 4 3
level tapemeasure measuringtape : 8 7 4
allenkey hexkey : 8 3 .6
hinge bracket : 7 5 1.5
pipe hose : 20 4 4
chain rope string : 18 12 2.5
wateringcan : 22 18 20
rake hoe : 30 8 5
flowerpot planter : 13 13 12
cactus succulent : 9 9 13
rose tulip sunflower : 7 7 24
binder folder : 30 24 3
clipboard : 31 22 1.5
stickynote postit : 7.6 7.6 1.2
magazine newspaper comic : 28 21 1
map poster calendar : 28 20 1
crayonbox pencilcase : 20 8 5
sharpener : 3 2 1.5
compass protractor : 11 6 1
inkbottle inkpad : 7 6 4
globe : 16 16 24
telescope binoculars : 16 13 6
hourglass timer stopwatch : 7 7 10
trophy medal : 9 9 17
crown tiara : 16 16 8
necklace earring brooch : 8 7 1
sunglasses goggles spectacles : 14 6 4.5
mask helmet : 24 20 16
tie bowtie ribbon : 12 6 1.5
scarf : 25 18 3
sandal flipflop heel : 25 9 6
baby bottlefeeder pacifier : 6 5 4
gift present parcel package : 16 12 10
medallion : 2.5 2.5 .3
banknote ticket : 15 7 .2
passport : 12.5 9 .6
flag : 20 14 1
vaseflower bouquet : 14 14 25
statuette bust idol : 7 7 13
snowman santa angel gnome : 7 6 11
skull bone : 12 8 8
lightbulb : 6 6 11
fuse resistor : 3 1.5 1
tripod stool chair table bench : 20 18 20
ladder : 30 12 4
bowlspoon : 14 4 3
mortar pestle : 12 12 9
scale : 22 20 5
thermostat remotecontrol : 16 5 2
snack chips cookiebox cereal : 16 6 20
pepper paprika : 8 7 7
saucepan : 40 20 10
wok : 38 28 9
powerstrip : 25 6 4
bank : 14 7 2
roller : 17 9 5
crimper stripper : 18 6 2
scanner : 17 8 7
cluster bunch : 13 10 5
gluestick : 9 2.5 2.5
trophycup : 17 11 18
spiderman superman batman : 10 9 16
bottleopener : 11 4 1
nailclippers : 8 2 1.5
handbell : 8 8 16
owl fox deer panda monkey : 7 6 9
gamecontroller : 16 10 5
graphicscard : 28 12 5
waffle pancake : 11 11 1.5
yogurt : 7 7 8
hub dock : 11 4 1.5
""".strip().splitlines():
    ws, v = line.split(":")
    for w in ws.split():
        SIZES[w] = tuple(float(x) / 100 for x in v.split())


# words that say little about the size: a describing word next to them tells more ("wrench tool", "toy helicopter")
VAGUE = set("tool toy shell adapter cup figure figurine statue doll object item thing stick opener piece model device holder set".split())


# the colours by which these are known; what is not listed comes in any colour
HUES = {w: c.split("/") for line in """
yellow : banana lemon corn cheese mustard rubberduck duckling pineapple honey butter
orange : orange carrot pumpkin basketball mango peach
red : tomato strawberry cherry ketchup chili chilli lobster crab ham rose beet radish
green : cucumber broccoli lettuce cabbage lime pear zucchini avocado cactus succulent leek asparagus watermelon frog turtle plant dinosaur
purple : eggplant grape
brown : potato kiwi bread toast bagel croissant pretzel baguette loaf cookie biscuit walnut almond peanut chocolate steak donut muffin coconut bean ginger
white : egg garlic cauliflower mushroom milk onion toiletpaper tissue golfball pingpongball skull bone snowman lightbulb bulb
red/green/yellow : apple bellpepper capsicum pepper
purple/green/red : grapes
red+blue : spiderman superman
red : santa mario firetruck ladybug tomatoes
yellow : pikachu spongebob minion bee sunflower
green : hulk luigi yoshi dinosaur crocodile alligator
blue : smurf sonic doraemon dolphin whale
brown : wooden wood bamboo cardboard leather teddy owl deer monkey violin guitar
gray : metal steel stainless iron silver aluminum aluminium wrench spanner elephant
yellow/orange : golden brass
""".strip().splitlines() for c, ws in [line.split(" : ")] for w in ws.split()}

# round with the table showing through the middle
# straight-edged, flat-sided things; things that grow: rounded, one bright colour all over; things made of wood unless the sentence says otherwise
BOXY = set("bar chocolatebar candybar book notebook box carton card brick block domino phone smartphone tablet eraser battery soap envelope pack packet cassette ruler dice cube tile calculator remote wallet".split())
GROWN = set("apple orange peach tomato lemon pear potato lime kiwi banana carrot cucumber eggplant corn strawberry grape cherry pepper bellpepper capsicum paprika onion mango plum avocado pumpkin radish chili broccoli fruit vegetable".split())
RINGS = set("watch wristwatch tape bracelet ring donut bagel washer necklace crown wreath tire hoop bangle".split())
