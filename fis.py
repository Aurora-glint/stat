# import urllib.request
#
# response = urllib.request.urlopen('http://www.baidu.com')
# html = response.read()
# print(html)

import urllib.parse
import urllib.request

data = bytes(urllib.parse.urlencode({'word':'hello'}),encoding='utf-8')

response = urllib.request.urlopen('https://www.baidu.com/',data=data)
html = response.read()
print(html)

