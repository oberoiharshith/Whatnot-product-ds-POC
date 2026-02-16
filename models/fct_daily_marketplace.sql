with base as (
  select
    event_time::date as event_date,
    count_if(event_type='session_start') as sessions,
    count_if(event_type='purchase') as purchases,
    sum(coalesce(order_value,0)) as gmv,
    sum(coalesce(platform_fee,0)) as fees
  from stg_events
  group by 1
)
select
  event_date,
  sessions,
  purchases,
  gmv,
  fees,
  case when gmv>0 then fees/gmv else 0 end as take_rate,
  case when sessions>0 then purchases*1.0/sessions else 0 end as conversion_rate
from base;
