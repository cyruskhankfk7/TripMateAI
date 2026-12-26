from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights

#results = tavily_search("Best Hotels in India")
#print(results)

flights = search_flights("Plana a 7 days India trip from Bangladesh")
print(flights)
