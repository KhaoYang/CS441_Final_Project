# CampusMatch data card

## Origin and scope

There are 170 real advertised offers and 152 simulated student profiles. The 1,824 choices, ranking judgments and informal profile text were generated with the fixed seed 441152. They are not collected human responses. The generator never reads model scores or test results, and the data do not come from an existing ML benchmark. They support a controlled feasibility experiment, not a claim about UIUC students' measured preferences. Origin is documented centrally rather than repeated in each response row.

## Actual listing sources

| Manager | Offers | Canonical buildings |
| --- | ---: | ---: |
| Green Street Realty | 45 | 24 |
| JSM | 58 | 26 |
| MHM | 12 | 6 |
| Smile | 18 | 14 |
| University Group | 37 | 12 |

Each offer preserves its source URL, observation time, quoted rent basis, price bounds/from flag, missing values, source fingerprint and canonical building ID. Public source facts were collected in the earlier CampusMatch inventory; collection dates are stored per row. No photos or full webpage copies are bundled.

## Price and feature definitions

Whole-unit rent is divided by one assumed resident per bedroom, or one for a studio. Per-person quotes are not divided again. Known monthly fees are added, while unquoted charges remain unknown. A stated reserve is an allowance, not a verified bill. Model costs are lower-bound scenarios and do not guarantee an all-inclusive lease price.

Approximate commute is geocoded straight-line distance times 1.25 divided by 80 meters/minute to three campus references, not a verified route or bus/bike estimate. Missing commute and space use medians from training buildings only. Unknown binary amenities use 0.5 in numerical features, and cannot satisfy confirmed-amenity filters. Hard space requirements use raw observed area rather than its imputation. Source availability and lease-year conflicts are retained. Lease length, noise, internet quality, maintenance quality, accessibility and move-in suitability are not verified ranking attributes.

## Generated preferences

Five overlapping scenario families emphasize affordability, walking, privacy, home study or a balance of factors. Budgets, stated priorities, room counts, car/pet needs and lifestyle answers vary across profiles. There are no sensitive demographic or identity fields. Hidden positive utility weights vary by scenario. Probabilistic choices allow disagreement, with a fixed noise law, occasional ties and skips. Separate ranking judgments use additional noise over eight offers. Generation assumptions are explicit in generate_data.py and protocol.json; they are not estimates of population behavior.

## Splits and permitted inputs

Student IDs split 106/23/23. Actual building banks split 50/16/16 (111/30/29 offers). Every comparison uses the profile's assigned building bank, so neither a training student nor a training building occurs in test. Ties/skips are excluded from binary fitting/scoring. Mirrored training examples are created only after splitting. The 32 model features use stated structured preferences and listing facts; profile prose, IDs and hidden generator values are excluded. Comparison explanations and confidence annotations are not exported.

The generated prose is deliberately human-like scenario writing. It is never presented as real student quotes. Real users can complete the supplied blank form, but its existence does not mean respondents were recruited. Keep any future raw human responses in private_responses/, which is excluded from Git and packaging.
