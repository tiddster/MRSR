from ratebeer import models

rb = models.Beer("/beer/b-nektar-ken-schramm-signature-series-the-heart-of-darkness/106749/")
ob = rb.get_reviews()
print(ob)

