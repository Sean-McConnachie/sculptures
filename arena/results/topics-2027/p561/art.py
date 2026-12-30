"""A Hill Made of Night.

We stand on a south-facing shore at 41 degrees north, at local midnight on the moonless
night of 4 July 2027, and look due south over the sea.  One million machines, the most
that an order of the FCC of 25 November 2026 allows (DA 26-1273), circle the Earth in
the six bands of height and tilt which that order lists.  Every one of them that is in
view is drawn, one for one, as the stroke it would leave in a 40 second exposure.  Where a
machine flies into or out of the Earth's own shadow its light reddens in the edge of the
atmosphere and goes out.  Nothing draws the hill: it is the part of the sky where even the highest
machines are in the shadow.  The middle band goes dark higher up, near the zenith, and
leaves a second, fainter red arch there.

From the order: the number, the heights, the tilts.
My choices: how many machines fly in each band, how many share a ring, rings evenly spaced
round the Earth (so at every hour of solar time: if all the sun-synchronous ones followed
the line of dawn and dusk, none would be seen from here at midnight), and how bright a
machine looks.

Star positions: HYG database v3.8, astronexus, CC BY-SA 2.5
(https://github.com/astronexus/HYG-Database); the list BRIGHT_STARS below stays under that licence.

Lengths are in canvas units (1024 across) unless a name ends in _px.
Earth radius = 1, axes fixed to the Earth: z = north pole, x = our meridian.
"""
import math
import numpy as np
from PIL import Image

RAD = math.pi / 180
KM = 1 / 6371.0

# ---- place and moment --------------------------------------------------------------------
SUN_DEC = 22.88          # degrees; Sun on 4 July 2027 (new Moon that night)
SUN_RA = 6.8805          # hours
LAT = 41.0               # degrees north
LST = SUN_RA + 12.0      # local midnight: the sidereal time is opposite the Sun
EXPOSURE = 40.0          # seconds
SPIN = 7.2921e-5         # Earth's rotation, rad/s

# ---- camera: stereographic, axis on the southern horizon ------------------------------------
CX = 512.0               # due south
HORIZON = 850.0
FOCAL = 520.0
VIEW = (0.0, 0.0, 1024.0)               # left, top, width of the picture: make it smaller to go closer

# ---- machines --------------------------------------------------------------------------------
MACHINES = 1_000_000                   # the most the order allows
BANDS = (                              # km from, km to, tilt from, tilt to: the six bands of the order
    (967, 1002, 99.4, 99.4), (707, 744, 97.2, 97.2), (565, 585, 97.7, 97.7),       # sun-synchronous
    (946, 978, 30.0, 30.0), (686, 718, 30.0, 30.0), (550, 568, 26.0, 32.0))
SHARE = (50, 20, 6, 8, 8, 8)           # per cent of the machines in each band (my choice)
RING = 560                             # machines to a ring (my choice): their strokes overlap into one line
TOP_ALT = 1002 * KM
STROKE_SIGMA = 0.152                   # half-width of a stroke (0.61 px at full size)
GAIN = 1.55                            # one exposure curve for all of it: a stroke's luminance
CURVE = 0.35                           # is GAIN * light ** CURVE, its hue kept
SPREAD = 0.45                          # difference in shine between orbits
TWINKLE = 0.18                         # ... and between neighbours in one orbit
TAPER = 0.22                           # share of a stroke, at each end, over which it fades in and out
THIN = 0.6                             # strokes thin as (1000 km / distance) ** THIN
FAR = (2000 * KM, 3300 * KM)           # between these distances a stroke goes over to a softer, fainter line
FAR_SIGMA = 0.26                       # half-width of the softest line
FAR_FADE = 0.36                        # light lost on the way
JITTER = 0.05                          # unevenness of the spacing between orbits

# ---- atmosphere -------------------------------------------------------------------------------
SCALE_H = 8 * KM
BEND = 0.0204                          # rad, sunlight grazing the ground
TAU = np.array([4.6, 9.0, 19.0])       # optical depth of the same grazing ray in R, G, B
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
SILVER = np.array([0.863, 0.890, 0.918])

BLOOM, BLOOM_SIGMA = 0.20, 5.0         # light scattered a little way by air and lens

# ---- stars and air ------------------------------------------------------------------------------
STAR_GAIN, STAR_POWER = 2.6, 0.52      # a star's trail is STAR_GAIN * 10 ** (-0.4 * STAR_POWER * magnitude)
CATALOGUE_GAIN = 1.5                   # the stars with names stand out a little
MW_GAIN = 2.0                          # the galaxy: kept low, so that the hill is black before it is starry
WARMTH = (0.30, 0.08, -0.22)           # its middle is made of old yellow stars
HAZE = 0.080                           # pale air in the last few degrees above the sea

# ---- sea -----------------------------------------------------------------------------------------
EYE = 8.0                              # metres above the water: a low bluff
SEA_RMS = 0.095                        # rms slope of the waves
SEA_POWER = 0.50                       # Fresnel reflectance on the picture's compressed scale
GLINT = 3.0                            # light is averaged at this power of the picture's scale
SEA_SOFT = 1.6                         # units, the blur of the mirrored sky
SEA_SMEAR = 14.0                       # units, up and down
MICRO = 0.045                          # rms slope of ripples finer than any pixel
SEA_COLOUR = 1.45                      # colour kept in the water, against the grey that mixing makes
INSTANTS = 2                           # the water is caught twice during the exposure

# The 538 real stars brighter than magnitude 5 in this view: right ascension (hours x 1000),
# declination (degrees x 100), magnitude x 10, colour index B-V x 10.
BRIGHT_STARS = """
14261,1918,0,12 18616,3878,0,0 19846,887,8,2 16490,-2643,11,19 20691,4528,12,1 17560,-3710,16,-2
18403,-3438,18,0 17622,-4300,19,4 18921,-2630,20,-1 17582,1256,21,2 15578,2671,22,0 20370,4026,22,7
17943,5149,22,15 16006,-2262,23,-1 16836,-3429,23,11 14750,2707,24,10 21736,988,24,15 17708,-3903,24,-2
17173,-1572,24,1 23063,2808,24,17 21310,6259,24,3 20770,3397,25,10 23079,1521,25,0 16619,-1057,25,0
16091,-1981,26,-1 19044,-2988,26,1 15283,-938,26,-1 15738,643,26,12 13911,1840,27,6 17513,-3730,27,-2
18350,-2983,27,14 19771,1061,27,15 16239,-369,27,16 16400,6151,27,9 14848,-1604,28,1 17725,457,28,12
16504,2149,28,9 17244,1439,28,12 17507,5230,28,10 16688,3160,28,6 16598,-2822,28,-2 18466,-2542,28,10
21784,-1613,28,2 19750,4513,29,0 19163,-2102,29,4 15981,-2611,29,-2 16353,-2559,29,3 21526,-557,29,8
22717,3022,29,9 22096,-32,30,10 18097,-3042,30,10 17793,-4013,30,5 19090,1386,30,0 16865,-3805,30,-2
21899,-3736,30,-1 14535,3831,30,2 19512,2796,30,11 20350,-1478,30,8 19209,6766,31,10 18294,-3676,31,16
17251,2484,31,1 17251,3681,32,14 17146,6571,32,-1 18761,-2699,32,-1 16961,938,32,12 17831,-3704,32,12
21216,3023,32,10 16305,-469,32,10 18355,-290,32,9 20188,-82,32,-1 15068,-2528,32,17 18982,3269,32,0
17367,-2500,33,-2 22911,-1582,33,1 15415,5897,33,12 17203,-4324,33,4 17984,-977,33,10 19116,-2767,33,12
19425,311,34,3 13578,-60,34,1 22181,5820,34,16 17173,-1573,34,3 20755,6184,34,9 22691,1083,34,-1
16002,-3840,34,-2 17774,2772,34,8 19104,-488,34,-1 15258,3331,35,10 16715,3892,35,9 15032,4039,35,10
18450,-4597,35,-2 19979,1949,35,16 22833,2460,35,9 18835,3336,35,0 18962,-2111,35,12 22170,620,35,1
15827,-343,35,0 17626,-1540,35,3 324,-882,36,12 16872,-3802,36,-2 14530,3037,36,13 20301,-1254,36,9
15617,-2814,36,14 16910,-4236,36,14 23032,4233,36,-1 20626,1460,36,4 15770,1542,36,1 22481,-2,36,4
15464,2911,37,3 15644,-2978,37,-2 19790,1853,37,13 23157,-2117,37,12 21668,-1666,37,3 17963,2925,37,9
23286,328,37,9 15847,448,37,1 18122,956,37,2 19922,641,37,9 21082,4393,37,16 14771,189,37,0 17892,5687,37,12
22877,-758,37,16 16365,1915,37,3 21247,3805,37,4 17798,271,38,0 19078,-2174,38,10 19495,5173,38,1
22522,5028,38,0 20661,1591,38,-1 21444,-2241,38,10 22117,2535,38,4 14686,1373,38,0 20795,-950,38,0
15580,1054,38,3 19285,5337,38,10 20227,4674,38,13 15712,2630,38,0 16515,198,38,0 17658,4601,38,-2
18126,2876,38,0 18229,-2106,38,2 15941,1566,38,5 18395,2177,38,12 18587,-824,38,13 17938,3725,39,14
22361,-139,39,-1 14718,-566,39,4 15948,-2921,39,-2 19875,101,39,6 19938,3508,39,10 15592,-1479,39,10
16329,4631,39,-2 17005,3093,39,0 19361,-1785,39,2 21264,525,39,5 16113,-2067,39,0 18011,293,39,0
20953,4117,39,0 19377,-4446,40,-1 19398,-4062,40,-1 20258,4771,40,15 23383,-2010,40,11 15849,-3363,40,0
22776,2357,40,11 21566,4559,40,9 16200,-1946,40,1 16032,5857,40,5 20490,3037,40,4 18994,1507,40,11
19028,-574,40,11 18091,250,40,9 20554,1130,40,-1 23989,686,40,4 22589,-12,40,-1 13825,1580,40,15
22827,-1359,40,16 14267,-600,41,5 22486,5842,41,8 18922,4395,41,14 21099,-1723,41,0 21368,1980,41,11
15812,1814,41,16 19167,-3934,41,12 19158,-3790,41,0 19921,-4187,41,11 20864,-2692,41,16 15897,-1673,41,10
20768,-2527,41,4 23666,563,41,5 15549,3136,41,-1 15960,2688,41,12 21744,2565,41,4 22266,3775,41,14
17395,3715,42,0 17440,-2418,42,3 22281,-778,42,10 14215,-1027,42,13 16606,-3526,42,15 22251,5704,42,3
22678,-2704,42,-1 18761,2055,42,5 16568,4244,42,0 22778,1217,42,5 20493,6299,42,2 16110,-3680,42,-2
16450,-1846,42,2 18786,-475,42,11 18908,3690,42,16 20761,3072,42,11 21290,3939,42,1 23239,-605,42,15
14027,154,42,1 16146,4493,42,0 19107,-3706,42,5 21725,5878,42,22 21780,4931,42,-1 16523,-3470,42,-2
17690,-1288,42,1 23265,-909,42,11 21757,6112,42,5 17609,-3864,43,11 18025,2160,43,4 22063,6463,43,4
19387,-4480,43,4 20778,1612,43,10 23466,638,43,11 17456,-2987,43,4 20223,5657,43,1 21371,-1683,43,9
22166,3318,43,5 16519,-1661,43,9 22107,-1387,43,-1 22525,-3235,43,0 20294,-1251,43,9 15408,3738,43,3
16123,-2087,43,8 20639,-111,43,9 17347,-1285,43,0 17256,-2660,43,9 18331,3606,43,12 17442,414,43,15
18746,3761,43,2 18784,1818,43,1 21742,1735,43,12 22492,4771,43,17 15297,-3015,44,11 19273,3813,44,13
21749,-3303,44,-1 19612,-129,44,-1 33,-601,44,16 18146,2081,44,-2 19996,-3528,44,-2 23434,-2064,44,15
15048,209,44,10 16900,1017,44,-1 17350,-2111,44,4 19668,1801,44,8 19684,1748,44,10 17512,2611,44,14
17975,3019,44,4 21299,3490,44,-1 23298,-918,44,-1 14838,-2796,44,14 15774,735,44,6 18029,131,44,0
22393,5223,44,10 23423,2340,44,6 19229,3915,44,-2 20044,-2771,44,16 20398,3219,44,13 20724,1507,44,3
20796,-503,44,16 19478,2466,44,15 16536,-2147,44,1 19568,738,44,12 14578,2975,45,4 14953,-435,45,3
21241,1001,45,5 16402,-2004,45,10 23065,382,45,-1 23111,-2374,45,9 14679,1642,45,0 19607,5022,45,4
21119,-2501,45,16 21736,2874,45,5 23701,178,45,2 23712,-1454,45,0 20263,2781,45,13 21160,-1137,45,9
21479,-2181,45,9 22140,-3299,45,1 22231,3971,45,14 22675,4428,45,13 15693,1967,45,1 20047,6787,45,13
21618,-1947,45,-2 14318,-1337,45,1 15074,2695,45,12 18187,-4595,45,10 19362,-1596,45,1 20756,5758,45,5
21499,2364,45,16 22508,4312,45,-1 17444,-509,45,4 17793,-2783,45,6 20790,3649,45,-1 23209,4941,45,3
14856,1910,45,7 15204,-1979,45,-1 19949,-2717,45,15 23117,941,45,16 23486,1276,45,9 16344,-2417,46,8
18135,-2846,46,9 22350,4654,46,-1 22409,4948,46,1 17594,-4651,46,0 20869,2710,46,8 21110,4765,46,16
16424,1403,46,0 16426,-2345,46,2 18912,2265,46,8 19139,-4050,46,11 19891,2408,46,0 16205,-2793,46,-2
17631,-812,46,1 23344,2374,46,2 15827,2607,46,8 15894,-2533,46,-1 18740,3961,46,2 19612,-2488,46,-1
14754,1696,46,10 15878,4245,46,6 19344,6571,46,0 89,-571,46,10 15570,-1006,46,10 20565,3525,46,16
16463,-837,46,2 18008,-369,46,4 18558,-4231,46,10 18937,420,46,2 15850,-2575,46,-1 18853,5939,46,12
15656,3664,46,-1 16831,-1078,46,5 17295,3729,46,0 18122,873,46,10 19442,34,46,6 20588,1467,46,1
22623,5155,46,3 23070,5005,46,11 15663,-3441,47,10 18084,-2958,47,8 18301,-2704,47,16 18394,-893,47,9
20018,2775,47,2 18001,1675,47,13 18487,-1457,47,1 18739,3967,47,2 21022,-3226,47,9 13533,-626,47,16
19656,3015,47,10 21629,-785,47,2 22726,-1883,47,14 21702,5119,47,-1 16900,-4236,47,4 18705,-905,47,4
19931,-2630,47,7 21172,1013,47,3 23555,-2091,47,0 19904,846,47,10 21299,-3217,47,1 23165,-2246,47,7
16047,4604,47,-1 17277,-45,47,11 21711,-1887,47,9 16150,3649,47,10 20878,-898,47,3 15854,2098,47,15
17997,-2382,47,0 19052,-4210,47,0 19530,3445,47,-2 20997,4752,47,-1 22055,-216,47,-1 15699,-1968,48,16
15711,-3471,48,-2 19270,2139,48,-1 21632,6208,48,2 23119,2547,48,13 18051,-818,48,4 18543,5705,48,6
20059,-3794,48,14 20296,3803,48,4 20344,-1276,48,0 20481,-1781,48,4 13293,547,48,16 17524,-2396,48,0
17836,-4009,48,3 22355,2833,48,0 22464,470,48,10 15854,3566,48,10 16503,-2512,48,-1 17820,-3170,48,0
18004,437,48,-1 20254,2559,48,-2 14300,3551,48,11 14724,2653,48,17 15035,2501,48,15 16305,-2861,48,0
17289,3310,48,-2 20222,4682,48,1 20887,4439,48,-1 21346,-4081,48,0 22421,138,48,-2 22696,2931,48,0
14470,-223,48,7 18423,-2054,48,13 20642,2120,48,0 20816,4611,48,6 14173,2509,48,5 16038,2280,48,1
16368,103,48,3 16821,4598,48,1 17018,-422,48,15 18433,6556,48,12 21073,-1985,48,2 22359,1221,48,-1
22511,-1068,48,-1 23296,4902,48,17 23696,-1782,48,8 15063,4765,48,6 16477,4188,48,13 17080,-3412,48,3
18768,2666,48,12 18951,-585,48,11 18979,-3711,48,4 14329,1631,48,12 16543,1149,48,15 16682,6459,48,12
16755,5678,48,4 19983,-2620,48,9 23110,5942,48,-1 16073,-1137,48,4 17947,-4434,48,12 18348,338,48,9
14390,845,49,0 14694,816,49,10 16368,3089,49,10 16646,4893,49,16 17538,5517,49,3 17724,-2168,49,5
18739,-3564,49,-2 18903,-2274,49,14 19259,-2526,49,6 22095,506,49,14 19773,-1976,49,11 21580,3853,49,11
16934,6513,49,5 17963,-4172,49,16 18725,-828,49,11 19294,-1895,49,10 19587,-4810,49,11 23978,-356,49,9
17090,1274,49,1 17536,5518,49,3 19738,3735,49,9 20833,-3378,49,10 22654,3905,49,-2 16057,-3860,49,-1
16091,-1980,49,0 19851,2261,49,-2 15016,-852,49,0 15244,-3152,49,4 16693,-1774,49,11 17089,5447,49,5
19927,5244,49,1 20494,-289,49,12 20612,-255,49,16 22920,882,49,0 13569,366,49,0 15403,-1032,49,5
18114,-4343,49,3 18338,2196,49,16 18529,-4591,49,-1 18887,5071,49,9 20748,2527,49,12 14181,-1630,49,17
14850,-230,49,10 15122,2487,49,4 16200,-1006,49,1 19615,-703,49,0 20157,3684,49,-1 20242,3681,49,2
20786,3437,49,13 23281,-773,49,16 19000,3215,49,15 20238,1520,49,1 20501,4895,49,-1 22169,-3255,49,5
15970,-1428,50,-1 19931,3849,50,-1 22867,4331,50,16 23449,126,50,0 23773,349,50,25 15963,5475,50,3
16056,-2587,50,12 18101,2222,50,17 18195,-2370,50,11 18198,3141,50,16 23414,6228,50,17 15671,-2382,50,13
17052,1409,50,16 23663,-1422,50,3 15530,4090,50,1 16024,2985,50,0 18399,5880,50,1 18937,420,50,2
19342,-542,50,9 19932,5885,50,16 75,-1051,50,16 14204,241,50,-1 15387,3029,50,6 18232,6440,50,4
19402,2962,50,-1 20072,-3206,50,12 22141,-3404,50,15 22941,4973,50,18 23316,-961,50,0 16135,1705,50,9
17985,-3025,50,17 18125,4346,50,9 18919,-2267,50,13 19024,4693,50,2 19232,5771,50,12 19576,1977,50,-1
19774,3373,50,5 16073,-1137,50,3 19107,-3706,50,3
"""


# =============================================================================== geometry
def local_axes():
    p = LAT * RAD
    up = np.array([math.cos(p), 0.0, math.sin(p)])
    south = np.array([math.sin(p), 0.0, -math.cos(p)])
    west = np.array([0.0, -1.0, 0.0])
    return south, west, up


def sun_vector():
    d = SUN_DEC * RAD
    return np.array([-math.cos(d), 0.0, math.sin(d)])


def project(f, w, u):
    """South, west, up -> x, y.  What stands behind us (f < -0.75) is sent far off the canvas."""
    k = FOCAL / (1.0 + np.maximum(f, -0.95))
    return np.where(f > -0.75, CX + k * w, -9e3), HORIZON - k * u


def unproject(x, y):
    a, b = (x - CX) / FOCAL, (HORIZON - y) / FOCAL
    q = a * a + b * b
    n = 1.0 / (1.0 + q)
    return (1.0 - q) * n, 2 * a * n, 2 * b * n


def check_geometry():
    """The hill follows from the numbers above: assert it before drawing anything."""
    a = 1.0 + TOP_ALT
    south, west, up = local_axes()
    anti = -sun_vector()
    d = math.degrees(math.acos(float(anti @ up)))
    rho = math.degrees(math.asin(1 / a))                 # shadow edge, from the midnight point
    see = math.degrees(math.acos(1 / a))                 # how far along the shell we can see
    t = (d - rho) * RAD
    ridge = math.degrees(math.atan2(a * math.cos(t) - 1, a * math.sin(t)))
    g = see * RAD
    bearing = math.degrees(math.acos((math.cos(rho * RAD) - math.cos(d * RAD) * math.cos(g))
                                     / (math.sin(d * RAD) * math.sin(g))))
    assert abs(rho + see - 90) < 1e-9
    assert abs(ridge - 61.8) < 0.1, ridge
    assert abs(bearing - 74.2) < 0.1, bearing
    top = HORIZON - FOCAL * math.tan(ridge * RAD / 2)
    half = FOCAL * math.tan(bearing * RAD / 2)
    print("ridge %.2f deg (y=%.1f), horizon bearings +/-%.2f deg (half-width %.1f)" % (ridge, top, bearing, half))


def extinction_mag(sin_e):
    return 0.12 / (np.maximum(sin_e, 0.0) + 0.025)


# =============================================================================== shadow colour
class Shadow:
    """Colour of sunlight on a machine D behind the Earth's centre and X outside the
    straight-line shadow: reddened, bent inward and spread by the air it grazed."""

    X0, DX, NX = -190 * KM, 1.0 * KM, 470
    ND, DMAX = 32, 1.45

    def __init__(self):
        g = np.linspace(0, 420, 6000) * KM
        air = np.exp(-g / SCALE_H)
        trans = np.exp(-TAU[None, :] * air[:, None])
        x = self.X0 + self.DX * np.arange(self.NX)
        self.table = np.zeros((self.ND, self.NX, 3), np.float32)
        disc = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
        weight = np.sqrt(1 - disc ** 2)
        weight /= weight.sum()
        for i in range(self.ND):
            depth = self.DMAX * i / (self.ND - 1)
            arrive = g - depth * BEND * air
            light = trans / (1 + depth * BEND * air / SCALE_H)[:, None]
            for q, wt in zip(disc, weight):
                xs = x + depth * math.tan(0.27 * RAD) * q
                for c in range(3):
                    self.table[i, :, c] += wt * np.interp(xs, arrive, light[:, c], left=0.0, right=1.0)

    def __call__(self, x, depth):
        """Bilinear lookup; machines on the day side are simply lit."""
        i = np.clip((x - self.X0) / self.DX, 0, self.NX - 1.001)
        j = np.clip(depth / self.DMAX * (self.ND - 1), 0, self.ND - 1.001)
        i0, j0 = i.astype(np.int32), j.astype(np.int32)
        fi, fj = (i - i0)[..., None].astype(np.float32), (j - j0)[..., None].astype(np.float32)
        t = self.table
        out = ((t[j0, i0] * (1 - fi) + t[j0, i0 + 1] * fi) * (1 - fj)
               + (t[j0 + 1, i0] * (1 - fi) + t[j0 + 1, i0 + 1] * fi) * fj)
        out[depth <= 0] = 1.0
        return out


# =============================================================================== canvas buffers
MARGIN = 8                             # pixels


class Buffer:
    def __init__(self, n, s, x0=0.0, y0=0.0):
        self.n, self.s, self.x0, self.y0 = n, s, x0, y0        # pixels a side, pixels per unit, corner
        self.rows = int(math.ceil((HORIZON + 6 - y0) * s))     # only the sky is stored
        self.wide = n + 2 * MARGIN                             # a margin, so lines run off the frame whole
        self.tall = self.rows + 2 * MARGIN
        self.rgb = np.zeros((3, self.tall * self.wide), np.float32)

    def splat(self, x, y, colour):
        """Bilinear deposits. x, y in units; colour (n, 3)."""
        n, rows = self.wide, self.tall
        px, py = (x - self.x0) * self.s - 0.5 + MARGIN, (y - self.y0) * self.s - 0.5 + MARGIN
        ok = (px >= 0) & (px < n - 1.001) & (py >= 0) & (py < rows - 1.001)
        px, py, colour = px[ok], py[ok], colour[ok]
        ix, iy = px.astype(np.int64), py.astype(np.int64)
        fx, fy = (px - ix).astype(np.float32), (py - iy).astype(np.float32)
        base = iy * n + ix
        size = rows * n
        for off, w in ((0, (1 - fx) * (1 - fy)), (1, fx * (1 - fy)), (n, (1 - fx) * fy), (n + 1, fx * fy)):
            idx = base + off
            for c in range(3):
                self.rgb[c] += np.bincount(idx, weights=w * colour[:, c], minlength=size).astype(np.float32)

    def blurred(self, sigma_px):
        out = np.empty((3, self.rows, self.n), np.float32)
        for c in range(3):
            whole = blur(self.rgb[c].reshape(self.tall, self.wide), sigma_px)
            out[c] = whole[MARGIN:MARGIN + self.rows, MARGIN:MARGIN + self.n]
        return out


def blur(a, sigma):
    r = max(1, int(math.ceil(3.2 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            out += w * (p[i:i + a.shape[0]] if axis == 0 else p[:, i:i + a.shape[1]])
        a = out
    return a


# =============================================================================== machines
def split(total, weights):
    n = np.floor(total * np.asarray(weights) / np.sum(weights)).astype(int)
    n[0] += total - n.sum()
    return n


def build_orbits(rng):
    """Rings of machines, their planes evenly spaced round the Earth in each band."""
    rows = []
    for (low, high, tilt0, tilt1), count in zip(BANDS, split(MACHINES, SHARE)):
        counts = [RING] * (count // RING) + ([count % RING] if count % RING else [])
        n = len(counts)
        node = 2 * math.pi * (np.arange(n) + JITTER * rng.normal(size=n) + rng.uniform()) / n
        alt = rng.uniform(low, high, n)
        gain = np.exp(rng.normal(-0.5 * SPREAD ** 2, SPREAD, n))
        rows.append((rng.uniform(tilt0, tilt1, n) * RAD, node, alt * KM, rng.uniform(0, 2 * math.pi, n),
                     gain, np.array(counts)))
    return [np.concatenate(v) for v in zip(*rows)]


def draw_machines(buf, far, rng, shadow):
    south, west, up = local_axes()
    sun = sun_vector()
    inc, node, alt, phase, gain, counts = build_orbits(rng)
    # unit vectors of every orbit plane
    p = np.stack([np.cos(node), np.sin(node), np.zeros_like(node)], 1)
    q = np.stack([-np.sin(node) * np.cos(inc), np.cos(node) * np.cos(inc), np.sin(inc)], 1)
    a = 1.0 + alt
    rate = np.sqrt(398600.4 / (a * 6371.0) ** 3)                 # rad/s
    n_orb = len(node)
    orb = np.repeat(np.arange(n_orb, dtype=np.int32), counts)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    u0 = phase[orb] + 2 * math.pi * (np.arange(len(orb)) - first[orb]) / counts[orb]
    twinkle = np.exp(rng.normal(0, TWINKLE, len(orb)))
    assert len(orb) == MACHINES
    # keep what is above the horizon at mid-exposure
    pu, qu = p @ up, q @ up
    high = a[orb] * (np.cos(u0) * pu[orb] + np.sin(u0) * qu[orb]) - 1.0
    keep = high > -0.004
    orb, u0, twinkle = orb[keep], u0[keep], twinkle[keep]

    def place(o, ang, t):
        """Position in the turning Earth's frame -> range, screen x, y, sin(elevation), shadow X, D."""
        c, s = np.cos(ang), np.sin(ang)
        r = [a[o] * (c * p[o, i] + s * q[o, i]) for i in range(3)]
        w = SPIN * t
        x, y, z = r[0] + w * r[1], r[1] - w * r[0], r[2]
        fx = x * south[0] + z * south[2]
        wx = -y
        ux = x * up[0] + z * up[2] - 1.0
        dist = np.sqrt(fx * fx + wx * wx + ux * ux)
        f, ww, uu = fx / dist, wx / dist, ux / dist
        rs = x * sun[0] + z * sun[2]
        off = np.sqrt(np.maximum((x * x + y * y + z * z) - rs * rs, 0)) - 1.0
        sx, sy = project(f, ww, uu)
        return dist, sx, sy, uu, off, -rs

    h = EXPOSURE / 2
    _, x0, y0, _, _, _ = place(orb, u0 - rate[orb] * h, -h)
    _, x1, y1, _, _, _ = place(orb, u0 + rate[orb] * h, h)
    inside = ((np.maximum(x0, x1) > -4) & (np.minimum(x0, x1) < 1028) & (np.maximum(y0, y1) > -4)
              & (np.minimum(y0, y1) < HORIZON + 4))
    length = np.hypot(x1 - x0, y1 - y0)
    inside &= length < 900
    orb, u0, twinkle, length = orb[inside], u0[inside], twinkle[inside], length[inside]
    order = np.argsort(length, kind="stable")
    orb, u0, twinkle, length = orb[order], u0[order], twinkle[order], length[order]
    print("machines", MACHINES, "above the horizon", int(keep.sum()), "in frame", len(orb))

    s = buf.s
    ink = STROKE_SIGMA * 1.19 * math.sqrt(2 * math.pi) * s       # px of full-peak width in a stroke
    ink *= min(1.0, STROKE_SIGMA * s / 0.55) ** 0.17             # small sizes blur strokes, and blurred ones print lighter
    total, i = 0, 0
    while i < len(orb):
        j = min(len(orb), i + 20_000)
        while (j - i) * (length[j - 1] * s + 4) > 900_000 and j - i > 1:
            j = i + max(1, (j - i) * 3 // 4)
        m = max(4, int(length[j - 1] * s) + 2)                   # about one position per pixel
        o, ang, ln, tw = orb[i:j], u0[i:j], length[i:j], twinkle[i:j]
        t = ((np.arange(m) + 0.5) / m - 0.5) * EXPOSURE
        e = np.clip((0.5 - np.abs(t / EXPOSURE)) / TAPER, 0, 1)
        soft = np.tile(e * e * (3 - 2 * e), j - i)
        oo = np.repeat(o, m)
        tt = np.tile(t, j - i)
        dist, x, y, sin_e, off, depth = place(oo, np.repeat(ang, m) + rate[oo] * tt, tt)
        ok = (sin_e > 0) & (off > -0.0295)
        idx = np.nonzero(ok)[0]
        dist, x, y, sin_e, off, depth = dist[idx], x[idx], y[idx], sin_e[idx], off[idx], depth[idx]
        light = (1000 * KM / dist) * 10 ** (-0.4 * extinction_mag(sin_e))
        colour = shadow(off, depth)
        lum = np.maximum(colour @ LUMA, 1e-7)
        level = GAIN * (light * lum) ** CURVE * (gain[o] * tw)[idx // m]     # the exposure curve
        level *= soft[idx] * np.minimum(1.0, 1000 * KM / dist) ** THIN
        dep = (level / lum * ink * (ln * s / m)[idx // m]).astype(np.float32)
        colour *= dep[:, None]
        colour *= SILVER[None, :].astype(np.float32) / SILVER.max()
        w = np.clip((dist - FAR[0]) / (FAR[1] - FAR[0]), 0, 1).astype(np.float32)
        w = w * w * (3 - 2 * w)
        buf.splat(x, y, colour * (1 - w)[:, None])
        away = w > 0
        far.splat(x[away], y[away], colour[away] * (w * (1 - FAR_FADE * w))[away, None])
        total += len(idx)
        i = j
    print("positions %.1f M" % (total / 1e6))


# =============================================================================== stars
def star_direction(ra_h, dec):
    """Right ascension (hours) and declination (rad) -> south, west, up at local midnight."""
    p = LAT * RAD
    ha = (LST - ra_h) * 15 * RAD
    sd, cd, ch = np.sin(dec), np.cos(dec), np.cos(ha)
    north = sd * math.cos(p) - cd * math.sin(p) * ch
    return -north, cd * np.sin(ha), sd * math.sin(p) + cd * math.cos(p) * ch


def sky_to_equatorial(f, w, u):
    p = LAT * RAD
    n = -f
    sd = u * math.sin(p) + n * math.cos(p)
    cc = u * math.cos(p) - n * math.sin(p)                       # cos(dec) cos(ha)
    ha = np.arctan2(w, cc)
    return LST * 15 * RAD - ha, np.arcsin(np.clip(sd, -1, 1))


def equatorial_vector(ra, dec):
    cd = np.cos(dec)
    return cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)


GAL = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                [0.4941094279, -0.4448296300, 0.7469822445],
                [-0.8676661490, -0.1980763734, 0.4559837762]])


class MilkyWay:
    """A model of the band's glow in its true place: disc, bulge, star clouds and dust.
    The position and tilt are real; the fine dust is seeded noise."""

    def __init__(self, rng):
        self.waves = []
        for octave in range(7):
            k = 5.0 * 1.9 ** octave
            for _ in range(9):
                v = rng.normal(size=3)
                v *= k * rng.uniform(0.75, 1.3) / np.linalg.norm(v)
                self.waves.append((octave, v.astype(np.float32), rng.uniform(0, 2 * math.pi)))

    def noise(self, g, lo, hi, fall):
        out = np.zeros(g[0].shape, np.float32)
        norm = 0.0
        for octave, v, ph in self.waves:
            if lo <= octave < hi:
                amp = fall ** (octave - lo)
                out += amp * np.sin(v[0] * g[0] + v[1] * g[1] + v[2] * g[2] + ph)
                norm += amp * amp / 2
        return out / math.sqrt(norm)

    def __call__(self, ra, dec):
        e = equatorial_vector(ra, dec)
        g = [(GAL[i, 0] * e[0] + GAL[i, 1] * e[1] + GAL[i, 2] * e[2]).astype(np.float32) for i in range(3)]
        b = np.degrees(np.arcsin(np.clip(g[2], -1, 1)))
        l = np.degrees(np.arctan2(g[1], g[0]))
        warp = 1.6 * self.noise(g, 0, 4, 0.6)
        bb = b + warp + 0.5
        al = np.abs(l)
        disc = (0.30 + 0.70 * np.exp(-al / 38)) * np.exp(-np.abs(bb) / (4.2 + 2.2 * np.exp(-al / 25)))
        bulge = 1.45 * np.exp(-np.sqrt((l / 12) ** 2 + ((b + 0.8) / 8.0) ** 2) * 1.2)
        clouds = (0.55 * np.exp(-((l - 27) / 5) ** 2 - ((b + 2.6) / 2.6) ** 2)
                  + 0.45 * np.exp(-((l - 13) / 3) ** 2 - ((b + 1.6) / 1.6) ** 2)
                  + 0.50 * np.exp(-((l - 2) / 5) ** 2 - ((b + 4.0) / 2.6) ** 2)
                  + 0.45 * np.exp(-((l - 74) / 9) ** 2 - ((b - 1.0) / 4.0) ** 2))
        glow = (disc + bulge + clouds) * (1 + 0.22 * self.noise(g, 1, 6, 0.75))
        # the Great Rift: dust along the plane that climbs away from it towards Ophiuchus
        rift = 0.4 + 5.5 * np.exp(-((l - 30) / 17) ** 2) + 1.2 * np.exp(-((l - 5) / 14) ** 2)
        n1, n2 = self.noise(g, 0, 7, 0.72), self.noise(g, 2, 7, 0.80)
        wide = 1.25 + 2.0 * np.exp(-((l - 27) / 19) ** 2)
        lane = np.exp(-((b - rift + 0.8 * wide * n1) / wide) ** 2)
        dark = 1.7 * lane * np.clip(0.75 + 0.55 * n2, 0, None)
        dark += 0.75 * np.exp(-(b / 12) ** 2) * np.clip(n1 * 0.6 + n2 * 0.5 - 0.35, 0, None)
        warm = np.exp(-np.sqrt((l / 16) ** 2 + (b / 10) ** 2))
        return np.maximum(glow, 0) * np.exp(-dark), np.exp(-dark), warm


STAR_TINT = np.array([[0.74, 0.84, 1.0], [0.90, 0.94, 1.0], [1.0, 0.97, 0.90], [1.0, 0.86, 0.68], [1.0, 0.74, 0.50]])
TINT_AT = np.array([-0.25, 0.10, 0.55, 1.10, 1.70])


def star_colour(bv):
    return np.stack([np.interp(bv, TINT_AT, STAR_TINT[:, c]) for c in range(3)], -1)


def trail(ra_h, dec, steps):
    """Screen positions of stars through the exposure: (n, steps) arrays."""
    t = ((np.arange(steps) + 0.5) / steps - 0.5) * EXPOSURE * SPIN / (15 * RAD)      # hours
    f, w, u = star_direction((ra_h[:, None] - t[None, :]), dec[:, None])
    x, y = project(f, w, u)
    return x, y, u


def draw_stars(buf, rng, milky):
    s = buf.s
    ink = 0.135 * 1.19 * math.sqrt(2 * math.pi) * s
    # --- star dust: five million candidates over the whole sphere, thinned by the galaxy
    n = 5_200_000
    z = rng.uniform(-1, 1, n)
    ra = rng.uniform(0, 24, n)
    mag = 9.6 + np.log10(np.maximum(rng.uniform(0, 1, n), 1e-9)) / 0.52
    pick = rng.uniform(0, 1, n)
    hue = rng.normal(0.55, 0.42, n)
    dec = np.arcsin(z)
    f, w, u = star_direction(ra, dec)
    x, y = project(f, w, u)
    ok = (u > 0) & (x > -3) & (x < 1027) & (y > -3)
    ra, dec, mag, pick, hue, u = ra[ok], dec[ok], mag[ok], pick[ok], hue[ok], u[ok]
    glow, clear, _ = milky(ra * 15 * RAD, dec)
    keep = pick < 0.065 * (0.45 + 0.55 * clear) + 0.55 * np.maximum(glow - 0.12, 0) ** 1.15
    keep |= mag < 6.2 - 1.2 * (pick > 0.5)
    ra, dec, mag, hue, u = ra[keep], dec[keep], np.maximum(mag[keep], 5.05), hue[keep], u[keep]
    print("faint stars in frame", len(ra))
    steps = 6
    m_eff = mag + extinction_mag(u)
    peak = STAR_GAIN * 10 ** (-0.4 * STAR_POWER * m_eff)
    col = star_colour(hue)
    for i in range(0, len(ra), 150_000):
        xs, ys, _ = trail(ra[i:i + 150_000], dec[i:i + 150_000], steps)
        ln = np.hypot(xs[:, -1] - xs[:, 0], ys[:, -1] - ys[:, 0]) * steps / (steps - 1) * s
        d = peak[i:i + 150_000] * ink * np.maximum(ln, 1.0) / steps
        c = np.repeat(col[i:i + 150_000] * d[:, None], steps, axis=0)
        buf.splat(xs.ravel(), ys.ravel(), c)


def draw_bright_stars(sky, s, ox, oy):
    """The catalogue stars, each a level dash with a soft lens glow that grows with its light."""
    rows, n = sky.shape[1:]
    cat = np.array([[float(v) for v in item.split(",")] for item in BRIGHT_STARS.split()])
    ra, dec, mag, bv = cat[:, 0] / 1000, cat[:, 1] / 100 * RAD, cat[:, 2] / 10, cat[:, 3] / 10
    xs, ys, u = trail(ra, dec, 9)
    col = star_colour(bv)
    for i in range(len(ra)):
        m = mag[i] + float(extinction_mag(u[i, 4]))
        if u[i, 4] < 0.003 or m > 7:
            continue
        light = 10 ** (-0.4 * STAR_POWER * m) * STAR_GAIN * CATALOGUE_GAIN
        fat = max(0.0, (5.4 - m) / 5.4)
        core = 0.135 * (1.0 + 3.2 * fat ** 1.1 + 0.9 * fat ** 4)
        layers = [(core, light)]
        if fat > 0.2:
            layers += [(core * 2.6, light * 0.28 * fat), (core * 7.0, light * 0.055 * fat ** 1.5)]
        for sig, amp in layers:
            sp = max(sig * s, 0.55)
            amp = amp * (sig * s / sp)
            r = int(3.6 * sp + 2 * s) + 2
            cx, cy = (xs[i, 4] - ox) * s - 0.5, (ys[i, 4] - oy) * s - 0.5
            x0, x1, y0, y1 = max(0, int(cx) - r), min(n, int(cx) + r + 1), max(0, int(cy) - r), min(rows, int(cy) + r + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            gx = np.arange(x0, x1)[None, :]
            gy = np.arange(y0, y1)[:, None]
            dx, dy = (xs[i, -1] - xs[i, 0]) * s * 9 / 8, (ys[i, -1] - ys[i, 0]) * s * 9 / 8
            L = math.hypot(dx, dy) + 1e-6
            ex, ey = dx / L, dy / L
            along = (gx - cx) * ex + (gy - cy) * ey
            across = -(gx - cx) * ey + (gy - cy) * ex
            past = np.maximum(np.abs(along) - L / 2, 0)
            shape = amp * np.exp(-0.5 * (past ** 2 + across ** 2) / sp ** 2)
            for c in range(3):
                sky[c, y0:y1, x0:x1] += (shape * col[i, c]).astype(np.float32)


def draw_air(sky, s, ox, oy, milky):
    """What lies behind everything: airglow, haze low down, and the galaxy's unresolved glow."""
    rows, n = sky.shape[1:]
    step = max(1, int(round(s)))                                  # the glow is soft: once per unit
    gx = ox + np.arange(0, n + 2 * step, step) / s
    gy = oy + np.arange(0, rows + 2 * step, step) / s
    X, Y = np.meshgrid(gx, gy)
    f, w, u = unproject(X, np.minimum(Y, HORIZON - 0.02))
    ra, dec = sky_to_equatorial(f, w, u)
    glow, _, warm = milky(ra, dec)
    clear = 10 ** (-0.4 * extinction_mag(u) * 1.25)
    deg = np.degrees(np.arcsin(np.clip(u, 0, 1)))
    layer = 1.0 / np.sqrt(1 - (np.cos(deg * RAD) / 1.014) ** 2)     # airglow, seen edge-on low down
    air = (0.72 + 0.28 * np.minimum(layer, 6.0)) * (0.35 + 0.65 * clear) / 0.9
    haze = 0.6 * np.exp(-(deg / 2.6)) + 0.4 * np.exp(-(deg / 11.0))
    base = np.array([0.0165, 0.0235, 0.0440])
    low = HAZE * np.array([0.60, 0.80, 1.0])
    mw = np.array([0.101, 0.098, 0.100])
    cloud = MW_GAIN * (0.45 * glow + 0.42 * np.maximum(glow - 0.35, 0) ** 1.5) * clear
    fields = [base[c] * air + low[c] * haze + mw[c] * (1 + WARMTH[c] * warm) * cloud for c in range(3)]
    for c in range(3):
        add_grid(sky[c], fields[c].astype(np.float32), step, 0.0)


def add_bloom(sky, s):
    """Light scattered a little way by air and lens."""
    step = max(1, int(round(s)))
    rows, n = sky.shape[1:]
    for c in range(3):
        a = np.pad(sky[c], ((0, -rows % step), (0, -n % step)), mode="edge")
        g = blur(a.reshape(a.shape[0] // step, step, a.shape[1] // step, step).mean(axis=(1, 3)), BLOOM_SIGMA * s / step)
        add_grid(sky[c], g * BLOOM, step, 0.5)


def add_grid(target, g, step, centre):
    """Add a coarse smooth field to a full-resolution channel, bilinearly."""
    rows, n = target.shape
    ty = np.clip((np.arange(rows) + 0.5) / step - centre, 0, g.shape[0] - 1.001)
    tx = np.clip((np.arange(n) + 0.5) / step - centre, 0, g.shape[1] - 1.001)
    iy, ix = ty.astype(int), tx.astype(int)
    fy, fx = (ty - iy)[:, None].astype(np.float32), (tx - ix)[None, :].astype(np.float32)
    for r in range(0, rows, 256):
        i, f = iy[r:r + 256], fy[r:r + 256]
        a, b = g[i], g[i + 1]
        target[r:r + 256] += ((a[:, ix] * (1 - fx) + a[:, ix + 1] * fx) * (1 - f)
                              + (b[:, ix] * (1 - fx) + b[:, ix + 1] * fx) * f).astype(np.float32)


def shoulder(sky, knee=0.50, top=0.97):
    """Soft limit on the strongest channel, colour kept."""
    room = top - knee
    for r in range(0, sky.shape[1], 256):
        block = sky[:, r:r + 256]
        v = block.max(axis=0)
        v2 = np.where(v > knee, knee + room * (1 - np.exp(-(np.maximum(v, knee) - knee) / room)), v)
        block *= (v2 / np.maximum(v, 1e-6))[None]


# =============================================================================== sea
def smear(a, sigma):
    """A vertical blur; what falls below the horizon is folded back up, as the mirror folds it."""
    reach = int(3 * sigma) + 1
    t = np.arange(-reach, reach + 1)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, ((reach, reach), (0, 0)), mode="symmetric")
    out = np.zeros_like(a)
    for i, v in enumerate(k):
        out += np.float32(v) * p[i:i + a.shape[0]]
    return out


def draw_sea(sky, s, n, bottom, ox, oy, rng, noise_rng):
    """Dark water: the finished sky mirrored in a field of small waves.  A wave finer than a
    pixel becomes a chance slope of the same strength, and slopes turned away are not seen."""
    y0 = int(math.ceil((HORIZON - oy) * s - 0.5))
    rows = bottom - y0
    out = np.zeros((3, rows, n), np.float32)
    # the mirror needs only the soft sky: one sample per unit, slightly blurred
    step = max(1, int(round(s)))
    hh, ww = y0 // step, n // step
    # averaged as light (the picture's scale is compressed), so that glints stay glints
    # and ripples finer than any pixel smear it up and down far more than sideways
    soft = []
    for c in range(3):
        a = sky[c, :hh * step, :ww * step].reshape(hh, step, ww, step).mean(axis=(1, 3)) ** GLINT
        soft.append(smear(blur(a, SEA_SOFT * s / step), SEA_SMEAR * s / step))
    waves = 110
    lam = np.exp(np.linspace(math.log(0.10), math.log(60.0), waves)) * rng.uniform(0.92, 1.08, waves)
    ang = rng.normal(0.18, 0.75, waves)                           # running mostly towards the shore
    share = np.where(lam < 12, 1.0, (12 / lam) ** 1.3)
    amp = SEA_RMS * np.sqrt(2 * share / share.sum())
    phases = rng.uniform(0, 2 * math.pi, (INSTANTS, waves))
    for r in range(0, rows, 64):
        yy = np.arange(r, min(rows, r + 64)) + y0
        X, Y = np.meshgrid(np.arange(n), yy)
        seen_sum = np.full(X.shape, 1e-6)
        draws = 26 if r < 24 * s else 14 if r < 60 * s else 9          # more where the waves are finest
        for q in range(INSTANTS):
            px = ox + (X + noise_rng.uniform(0, 1, X.shape)) / s
            py = np.maximum(oy + (Y + noise_rng.uniform(0, 1, X.shape)) / s, HORIZON + 0.05)
            f, w, u = unproject(px, py)
            down = np.maximum(-u, 1e-4)
            wx, wy = EYE * w / down, EYE * f / down               # where this ray meets the water
            foot = EYE / down / (FOCAL / (1 + f) * s) / np.sqrt(down)      # metres per pixel there
            near, far = float(foot.min()), float(foot.max())
            sx, sy, lost = np.zeros(px.shape), np.zeros(px.shape), np.full(px.shape, MICRO ** 2)
            for lm, an, p0, am in zip(lam, ang, phases[q], amp):
                if lm / (2.5 * near) <= 0.4:                      # finer than a pixel: chance slopes
                    lost += am * am / 2
                    continue
                k = 2 * math.pi / lm
                c = am * np.cos((k * math.sin(an)) * wx + (k * math.cos(an)) * wy + p0)
                if lm / (2.5 * far) < 1.4:
                    seen = np.clip(lm / (2.5 * foot) - 0.4, 0, 1)
                    c *= seen
                    lost += am * am / 2 * (1 - seen ** 2)
                sx += c * math.sin(an)
                sy += c * math.cos(an)
            sd = np.sqrt(lost)
            for _ in range(draws):
                gx = sx + 0.5 * sd * noise_rng.normal(size=sx.shape)
                gy = sy + 0.85 * sd * noise_rng.normal(size=sx.shape)
                nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
                nx, ny = -gx * nz, -gy * nz
                dot = w * nx + f * ny + u * nz
                rw, rf, ru = w - 2 * dot * nx, f - 2 * dot * ny, np.abs(u - 2 * dot * nz)
                facing = np.maximum(-dot, 0.1 * down + 0.004)         # slopes turned away are hardly seen
                shine = (0.02 + 0.98 * (1 - np.clip(-dot, 0, 1)) ** 5) ** (SEA_POWER * GLINT) * facing
                seen_sum += facing
                tx, ty = project(rf, rw, ru)
                tx = np.clip((tx - ox) * s / step - 0.5, 0, ww - 1.001)
                ty = np.clip((ty - oy) * s / step - 0.5, 0, hh - 1.001)
                ix, iy = tx.astype(np.int32), ty.astype(np.int32)
                fx, fy = tx - ix, ty - iy
                for c in range(3):
                    g = soft[c]
                    v = ((g[iy, ix] * (1 - fx) + g[iy, ix + 1] * fx) * (1 - fy)
                         + (g[iy + 1, ix] * (1 - fx) + g[iy + 1, ix + 1] * fx) * fy)
                    out[c, r:r + len(yy)] += (v * shine).astype(np.float32)
        out[:, r:r + len(yy)] = (out[:, r:r + len(yy)] / seen_sum[None].astype(np.float32)) ** (1 / GLINT)
    grey = np.tensordot(LUMA, out, axes=(0, 0))
    for c, deep in enumerate((0.0040, 0.0070, 0.0115)):
        out[c] = np.maximum(grey + (out[c] - grey) * SEA_COLOUR, 0) + deep
    return y0, out


# =============================================================================== the picture
def render(width, height, seed):
    check_geometry()
    vx, vy, vw = VIEW
    over = 1 if width >= 3000 or vw < 600 else 2                  # small sizes: draw at twice the size
    n = width * over
    s = n / vw
    sky_top = min(vy, 420.0) if vy + vw > HORIZON else vy
    root = np.random.SeedSequence(seed)
    seeds = [np.random.default_rng(q) for q in root.spawn(6)]
    shadow = Shadow()
    milky = MilkyWay(seeds[1])
    buf, far = Buffer(n, s, vx, sky_top), Buffer(n, s, vx, sky_top)
    draw_machines(buf, far, seeds[0], shadow)
    soft = far.blurred(max(FAR_SIGMA * s, 0.6))
    del far
    draw_stars(buf, seeds[2], milky)
    sky = buf.blurred(max(STROKE_SIGMA * s, 0.55))
    sky += soft
    del buf, soft
    add_bloom(sky, s)
    draw_bright_stars(sky, s, vx, sky_top)
    draw_air(sky, s, vx, sky_top, milky)
    shoulder(sky)
    top_px = int(round((vy - sky_top) * s))
    y0, sea = draw_sea(sky, s, n, max(top_px + n, int((HORIZON - sky_top) * s) + 8), vx, sky_top, seeds[3], seeds[4])
    full = np.concatenate([sky[:, :y0], sea], axis=1)[:, top_px:top_px + n]
    del sky, sea
    if over > 1:
        full = full.reshape(3, height, over, width, over).mean(axis=(2, 4))
    grain = seeds[5].standard_normal((height, width), dtype=np.float32)
    out = np.empty((height, width, 3), np.uint8)
    for r in range(0, height, 256):
        b = full[:, r:r + 256]
        lum = b.mean(axis=0)
        g = grain[r:r + 256] * (0.0035 + 0.011 * np.sqrt(np.clip(lum, 0, 1)))
        for c in range(3):
            dither = seeds[5].random(g.shape, dtype=np.float32) + seeds[5].random(g.shape, dtype=np.float32) - 1
            out[r:r + 256, :, c] = np.clip((b[c] + g) * 255 + 0.7 * dither + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")
