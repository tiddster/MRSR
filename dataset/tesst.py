from requests import request


def post(url, data=None, json=None, **kwargs):
    r"""Sends a POST request.

    :param url: URL for the new :class:`Request` object.
    :param data: (optional) Dictionary, list of tuples, bytes, or file-like
        object to send in the body of the :class:`Request`.
    :param json: (optional) json data to send in the body of the :class:`Request`.
    :param \*\*kwargs: Optional arguments that ``request`` takes.
    :return: :class:`Response <Response>` object
    :rtype: requests.Response
    """

    return request('post', url, data=data, json=json, **kwargs)

review = "We got our first Senseo during their Drop the Drip online promotion in December.  My husband loved the coffee, especially the Medium Roast.  We ended up buying another Senseo for him to use at work.  I don't drink coffee, so this was the perfect solution.  No more making a pot and tossing the rest.  He can get a cup of joe or make two if he wants.  The pods were a little pricey though... at Walmart they average around $3.84 for 10 or .38 each.  Buying bulk like this, it makes them .25 each at the current price of $17.96.  They come each in their own bag of 18, so no worries about freshness.  My Dad also got a Senseo via Drop the Drip and we just sent him some Medium Roast because he loves it too.  It is a great gift for Senseo lovers.  He lives in a small town and never thought to look to Amazon for his Senseo coffee needs!  I think when he runs out, he will be on Amazon looking to buy the multi-pack."

json = {
  "input": review,
  "steps": [{
    "skill": "summarize"
  }]
}

url = "https://api.oneai.com/api/v0/pipeline"

print(post(url, json=json))